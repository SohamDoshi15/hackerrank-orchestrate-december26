from __future__ import annotations

import math
import re
from collections import defaultdict
from datetime import date, timedelta

from models import AllocationItem, CandidateMetrics, CaseBundle, DeliveryRecord
from nl_schema import ValidatedNLParams


def _add_days(iso_date: str, days: int) -> str:
    return (date.fromisoformat(iso_date) + timedelta(days=days)).isoformat()


def _verify_validated_params_against_bundle(
    bundle: CaseBundle,
    vp: ValidatedNLParams,
) -> list[str]:
    """Independently verify ValidatedNLParams & provenance against CaseBundle without trusting VERIFIED/bool flags."""
    errs: list[str] = []
    req = bundle.request
    q_norm = re.sub(r"\s+", " ", req.question.strip().lower())
    campaign_ads = {a.ad_id for a in bundle.ads if a.ad_source == "campaign"}
    case_scopes = {s.scope_id for s in bundle.scopes if s.case_id == req.case_id}

    # 1. Independently check incentive_rule_verified when incentive_cost_usd is present
    if req.incentive_cost_usd is not None:
        inc = vp.validated_extraction.incentive_rule
        inc_ok = (
            inc is not None
            and inc.confidence != "AMBIGUOUS"
            and bool(inc.original_text_evidence.strip())
            and re.sub(r"\s+", " ", inc.original_text_evidence.strip().lower()) in q_norm
            and (inc.incentive_cost_usd is None or abs(inc.incentive_cost_usd - req.incentive_cost_usd) <= 1e-4)
            and (inc.apply_incentive_subtraction or "subtract the per-order incentive" not in q_norm)
        )
        if vp.incentive_rule_verified and not inc_ok:
            errs.append("Tampered incentive_rule_verified=True: incentive_rule is missing, ambiguous, or ungrounded in bundle")

    # 2. Independently check each per_ad_contribution entry
    for item in vp.validated_extraction.per_ad_contributions:
        if item.entity_ref in vp.per_ad_contributions or item.validation_status == "VERIFIED":
            if item.confidence == "AMBIGUOUS":
                errs.append(f"Ambiguous per_ad_contribution marked VERIFIED for {item.entity_ref}")
            if item.entity_ref not in campaign_ads:
                errs.append(f"Unauthorized ad_id '{item.entity_ref}' in per_ad_contributions")
            if item.effective_date is not None:
                if item.effective_date > req.as_of:
                    errs.append(f"Post-as_of effective_date {item.effective_date} for {item.entity_ref}")
                if item.effective_date_evidence is not None:
                    ev = item.effective_date_evidence
                    matched = any(
                        lim.limit_id == ev.source_record_id
                        and lim_ad == item.entity_ref
                        and lim.effective_on == item.effective_date
                        and lim.effective_on <= req.as_of
                        for (_, lim_ad), lim in bundle.ad_limits.items()
                    )
                    if not matched and not (
                        ev.source_field in {"request.as_of", "as_of"}
                        and ev.source_record_id == req.case_id
                        and req.as_of == item.effective_date
                    ):
                        errs.append(f"Tampered/ungrounded effective_date_evidence {ev.source_record_id} for {item.entity_ref}")
                elif item.effective_date not in req.question and item.effective_date not in item.original_text_evidence:
                    errs.append(f"Ungrounded effective_date {item.effective_date} for {item.entity_ref}")

    # 3. Independently check reservation_options
    for r_item in vp.validated_extraction.reservation_options:
        if r_item.entity_ref in vp.reservation_prices or r_item.validation_status == "VERIFIED":
            if r_item.entity_ref not in campaign_ads:
                errs.append(f"Unauthorized ad_id '{r_item.entity_ref}' in reservation_options")
            if r_item.scope_id is not None and r_item.scope_id not in case_scopes:
                errs.append(f"Unauthorized scope_id '{r_item.scope_id}' in reservation_options")
            matched_lim = any(
                lim_ad == r_item.entity_ref
                and (r_item.scope_id is None or lim_sc == r_item.scope_id)
                and lim.max_spend_usd is not None
                and abs(lim.max_spend_usd - r_item.reservation_price_usd) <= 1e-4
                and re.sub(r"\s+", " ", r_item.original_text_evidence.strip().lower()) in re.sub(r"\s+", " ", lim.reason.strip().lower())
                for (lim_sc, lim_ad), lim in bundle.ad_limits.items()
            )
            if not matched_lim:
                errs.append(f"Reservation price {r_item.reservation_price_usd} ungrounded in ad_limits for {r_item.entity_ref}")

    return errs


def verify_case_decision(
    bundle: CaseBundle,
    candidates: list[CandidateMetrics],
    allocations: list[AllocationItem],
    unallocated_budget_usd: float,
    per_ad_contributions: dict[str, float] | None = None,
    reservation_mode: bool = False,
    reservation_prices: dict[str, float] | None = None,
    incentive_rule_verified: bool = True,
    validated_params: ValidatedNLParams | None = None,
) -> list[str]:
    """Independently recompute metrics, caps, and eligibility from CaseBundle and verify CandidateMetrics & allocations."""
    errors: list[str] = []
    req = bundle.request
    as_of = req.as_of

    requires_nl_financials = req.objective == "net_value" and req.outcome_value_usd is None
    if requires_nl_financials and validated_params is None:
        errors.append(
            f"validated_params is mandatory for net_value case '{req.case_id}' with missing outcome_value_usd"
        )

    if validated_params is not None:
        errors.extend(_verify_validated_params_against_bundle(bundle, validated_params))

    # 1. Temporal cutoff checks on retrieved bundle
    for d in bundle.deliveries:
        if d.delivery_date > as_of:
            errors.append(f"Delivery {d.delivery_id} date {d.delivery_date} > as_of {as_of}")
    for o in bundle.outcomes.values():
        if o.reported_on > as_of:
            errors.append(f"Outcome {o.report_id} reported_on {o.reported_on} > as_of {as_of}")
    for s in bundle.secondary_reports.values():
        if s.reported_on > as_of:
            errors.append(f"Secondary {s.report_id} reported_on {s.reported_on} > as_of {as_of}")
    for lim in bundle.ad_limits.values():
        if lim.reported_on > as_of or lim.effective_on > as_of:
            errors.append(f"AdLimit {lim.limit_id} exceeds as_of {as_of}")

    # 2. Independently group deliveries and verify CandidateMetrics against CaseBundle
    ad_map = {a.ad_id: a for a in bundle.ads}
    scope_map = {s.scope_id: s for s in bundle.scopes}
    grouped: dict[tuple[str, str], list[DeliveryRecord]] = defaultdict(list)
    for d in bundle.deliveries:
        grouped[(d.ad_id, d.scope_id)].append(d)

    cand_map = {(c.ad_variant_id, c.scope_id): c for c in candidates}
    for key, deliveries in grouped.items():
        ad_id, scope_id = key
        c = cand_map.get(key)
        if c is None:
            continue

        ad = ad_map.get(ad_id)
        scope = scope_map.get(scope_id)
        if ad is None or scope is None:
            errors.append(f"Candidate {key} missing from bundle ads/scopes")
            continue

        # Verify ownership & eligibility
        if c.eligible != (scope.eligible == 1):
            errors.append(f"Corrupted eligibility for {key}: {c.eligible} != {scope.eligible == 1}")
        if c.ad_source != ad.ad_source:
            errors.append(f"Corrupted ad_source for {key}: {c.ad_source} != {ad.ad_source}")

        # Verify spend_usd
        exp_spend = round(sum(d.spend_usd for d in deliveries), 2)
        if abs(c.spend_usd - exp_spend) > 0.01:
            errors.append(f"Corrupted spend_usd for {key}: {c.spend_usd} != {exp_spend}")

        # Verify primary outcomes & value
        dids = [d.delivery_id for d in deliveries]
        out_snaps = [bundle.outcomes.get(did) for did in dids]
        if any(o is None or o.count is None for o in out_snaps):
            has_pending = any(
                o is not None and o.count is None and o.settles_on is not None and o.settles_on > as_of
                for o in out_snaps
            )
            exp_p_status = "pending" if has_pending else "unavailable"
            if c.primary.status != exp_p_status:
                errors.append(f"Corrupted primary status for {key}: {c.primary.status} != {exp_p_status}")
            if c.primary.value is not None:
                errors.append(f"Non-null primary value on {c.primary.status} for {key}")
        else:
            exp_qo = sum(o.count for o in out_snaps if o is not None and o.count is not None)
            if c.qualifying_outcomes != exp_qo:
                errors.append(f"Corrupted qualifying_outcomes for {key}: {c.qualifying_outcomes} != {exp_qo}")
            if req.objective == "cost_per_outcome":
                if exp_qo <= 0:
                    if c.primary.status != "unavailable" or c.primary.value is not None:
                        errors.append(f"Zero outcome cost_per_outcome must be unavailable/None for {key}")
                else:
                    exp_cpo = round(exp_spend / exp_qo, 2)
                    if c.primary.status != "confirmed" or c.primary.value is None or abs(float(c.primary.value) - exp_cpo) > 0.02:
                        errors.append(f"Corrupted cost_per_outcome for {key}: {c.primary.value} != {exp_cpo}")
            elif req.objective == "max_confirmed_outcomes":
                if c.primary.status != "confirmed" or c.primary.value != exp_qo:
                    errors.append(f"Corrupted max_confirmed_outcomes for {key}: {c.primary.value} != {exp_qo}")
            elif req.objective == "net_value":
                unit_val = (
                    per_ad_contributions.get(ad_id)
                    if per_ad_contributions and ad_id in per_ad_contributions
                    else req.outcome_value_usd
                )
                # Independently verify per-ad contribution against question if provided via NL
                if per_ad_contributions and ad_id in per_ad_contributions:
                    q_bindings = re.findall(
                        r"\$(\d+(?:\.\d+)?)\s+(?:per qualifying unit\s+)?for\s+(ad_\d+)",
                        req.question.lower(),
                    )
                    q_for_ad = [float(v) for v, aid in q_bindings if aid == ad_id]
                    if q_for_ad and all(abs(v - unit_val) > 1e-4 for v in q_for_ad):
                        errors.append(
                            f"Contribution {unit_val} mismatches question terms {q_for_ad} for {key}"
                        )

                if unit_val is None or (req.incentive_cost_usd is not None and not incentive_rule_verified):
                    if c.primary.status != "unavailable" or c.primary.value is not None:
                        errors.append(f"Unverified/missing net_value or incentive must be unavailable/None for {key}")
                elif reservation_mode or c.is_reservation_option:
                    res_price = (
                        reservation_prices.get(ad_id, req.budget_usd)
                        if reservation_prices
                        else req.budget_usd
                    )
                    # Independently verify reservation_price and contribution against bundle.ad_limits provenance
                    lim_row = bundle.ad_limits.get((scope_id, ad_id))
                    if lim_row is not None:
                        m_res = re.search(r"full \$(\d+(?:\.\d+)?)\s+booking", lim_row.reason.lower())
                        if m_res and abs(float(m_res.group(1)) - res_price) > 1e-4:
                            errors.append(
                                f"Reservation price {res_price} mismatches ad_limits booking price {m_res.group(1)} for {key}"
                            )
                        m_con = re.search(r"contribution is \$(\d+(?:\.\d+)?)\s+per qualifying order", lim_row.reason.lower())
                        if m_con and abs(float(m_con.group(1)) - unit_val) > 1e-4:
                            errors.append(
                                f"Contribution {unit_val} mismatches ad_limits contribution {m_con.group(1)} for {key}"
                            )
                    if exp_spend <= 0:
                        if c.primary.status != "unavailable":
                            errors.append(f"Zero spend reservation must be unavailable for {key}")
                    else:
                        exp_proj = math.floor(res_price * (exp_qo / exp_spend))
                        inc = req.incentive_cost_usd or 0.0
                        exp_nv = round(exp_proj * (unit_val - inc) - res_price, 2)
                        if (
                            c.primary.status != "projected"
                            or c.projected_outcomes != exp_proj
                            or c.primary.value is None
                            or abs(float(c.primary.value) - exp_nv) > 0.02
                        ):
                            errors.append(f"Corrupted projected net_value for {key}: {c.primary.value} != {exp_nv}")
                else:
                    inc = req.incentive_cost_usd or 0.0
                    exp_nv = round(exp_qo * (unit_val - inc) - exp_spend, 2)
                    if c.primary.status != "confirmed" or c.primary.value is None or abs(float(c.primary.value) - exp_nv) > 0.02:
                        errors.append(f"Corrupted confirmed net_value for {key}: {c.primary.value} != {exp_nv}")

        # Verify secondary metric pooling & operator
        sec_snaps = [bundle.secondary_reports.get(did) for did in dids]
        if any(s is None or s.numerator is None for s in sec_snaps):
            has_pending = any(
                s is not None and s.numerator is None and s.settles_on is not None and s.settles_on > as_of
                for s in sec_snaps
            )
            exp_s_status = "pending" if has_pending else "unavailable"
            if c.secondary.status != exp_s_status or c.secondary.meets_limit is not None:
                errors.append(f"Corrupted secondary pending/unavailable for {key}")
        elif any(s is not None and (s.denominator is None or s.denominator <= 0) for s in sec_snaps):
            if c.secondary.status != "unavailable" or c.secondary.meets_limit is not None:
                errors.append(f"Corrupted zero/null denominator secondary for {key}")
        else:
            exp_num = sum(s.numerator for s in sec_snaps if s is not None and s.numerator is not None)
            exp_den = sum(s.denominator for s in sec_snaps if s is not None and s.denominator is not None)
            exp_sec_val = round((exp_num / exp_den) * 100.0, 2)
            is_partial = any(
                s is not None
                and ((s.settles_on is not None and s.settles_on > as_of) or (s.settles_on is None and _add_days(d.delivery_date, s.window_days) > as_of))
                for d, s in zip(deliveries, sec_snaps)
            )
            if is_partial:
                if c.secondary.status != "partial_window" or c.secondary.meets_limit is not None:
                    errors.append(f"Corrupted partial_window secondary for {key}")
            else:
                exp_meets = (exp_sec_val <= req.secondary_limit_pct) if req.secondary_operator == "<=" else (exp_sec_val >= req.secondary_limit_pct)
                if (
                    c.secondary.status != "confirmed"
                    or c.secondary.value is None
                    or abs(c.secondary.value - exp_sec_val) > 0.02
                    or c.secondary.meets_limit != exp_meets
                ):
                    errors.append(f"Corrupted secondary metric/meets_limit for {key}")

        # Verify caps against bundle
        lim = bundle.ad_limits.get((scope_id, ad_id))
        exp_ad_cap = 0.0 if (lim and lim.remaining_capacity == 0) else (lim.max_spend_usd if lim else None)
        if c.ad_max_spend_usd != exp_ad_cap:
            errors.append(f"Corrupted ad_max_spend_usd for {key}: {c.ad_max_spend_usd} != {exp_ad_cap}")
        if c.scope_max_spend_usd != scope.max_spend_usd:
            errors.append(f"Corrupted scope_max_spend_usd for {key}: {c.scope_max_spend_usd} != {scope.max_spend_usd}")

    # 3. Budget reconciliation
    total_alloc = round(sum(a.allocation_usd for a in allocations), 2)
    if round(total_alloc + unallocated_budget_usd, 2) != round(req.budget_usd, 2):
        errors.append(
            f"Budget mismatch: alloc({total_alloc}) + unalloc({unallocated_budget_usd}) != budget({req.budget_usd})"
        )
    if unallocated_budget_usd < -1e-6:
        errors.append(f"Negative unallocated_budget_usd: {unallocated_budget_usd}")

    # 4. Independently verify allocations against bundle & recomputed eligibility/caps
    scope_totals: dict[str, float] = defaultdict(float)
    for a in allocations:
        if a.allocation_usd <= 0:
            errors.append(f"Non-positive allocation for {a.ad_variant_id} in {a.scope.scope_id}")
        key = (a.ad_variant_id, a.scope.scope_id)
        c = cand_map.get(key)
        ad = ad_map.get(a.ad_variant_id)
        scope = scope_map.get(a.scope.scope_id)
        if c is None or ad is None or scope is None:
            errors.append(f"Allocated unknown candidate {key}")
            continue
        if scope.eligible != 1:
            errors.append(f"Allocated ineligible scope {a.scope.scope_id}")
        if ad.ad_source != "campaign":
            errors.append(f"Allocated peer ad {a.ad_variant_id}")
        if c.primary.status not in ("confirmed", "projected"):
            errors.append(f"Allocated non-confirmed/projected primary status {c.primary.status} for {key}")
        if c.secondary.status != "confirmed" or c.secondary.meets_limit is not True:
            errors.append(f"Allocated candidate failing/unconfirmed secondary limit for {key}")
        lim = bundle.ad_limits.get((a.scope.scope_id, a.ad_variant_id))
        exp_ad_cap = 0.0 if (lim and lim.remaining_capacity == 0) else (lim.max_spend_usd if lim else None)
        if exp_ad_cap is not None and a.allocation_usd > exp_ad_cap + 1e-6:
            errors.append(f"Allocation {a.allocation_usd} exceeds ad cap {exp_ad_cap} for {key}")
        scope_totals[a.scope.scope_id] += a.allocation_usd

    for sid, stotal in scope_totals.items():
        sc = scope_map.get(sid)
        if sc and sc.max_spend_usd is not None and stotal > sc.max_spend_usd + 1e-6:
            errors.append(f"Scope {sid} total {stotal} exceeds shared cap {sc.max_spend_usd}")

    return errors
