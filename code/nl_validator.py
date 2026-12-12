from __future__ import annotations

import re
from datetime import date

from models import CaseBundle
from nl_schema import NLInstructionExtraction, StructuredEvidenceRef, ValidatedNLParams


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _authorized_texts_for_entity(bundle: CaseBundle, entity_ref: str | None) -> list[str]:
    """Return authorized texts scoped to entity_ref so one ad's ad_limits.reason cannot be cited for another ad."""
    texts = [bundle.request.question, bundle.brief.raw_markdown]
    for (scope_id, ad_id), lim in bundle.ad_limits.items():
        if entity_ref is None or entity_ref == ad_id or entity_ref == scope_id:
            texts.append(lim.reason)
    for out in bundle.outcomes.values():
        if out.measurement_definition:
            texts.append(out.measurement_definition)
    for ab in bundle.ab_tests:
        texts.extend([ab.assignment_method, ab.changed_element, ab.held_fixed])
    return [_norm(t) for t in texts if t]


def _evidence_exists(evidence: str, auth_texts: list[str]) -> bool:
    ev = _norm(evidence)
    if not ev:
        return False
    return any(ev in t for t in auth_texts)


def _number_in_text(val: float, text: str) -> bool:
    if float(val).is_integer():
        iv = str(int(val))
        if re.search(rf"(?<!\d){re.escape(iv)}(?!\d)", text):
            return True
    s2 = f"{val:.2f}".rstrip("0").rstrip(".")
    for cand in {f"{val:.2f}", s2, str(val)}:
        if cand in text:
            return True
    return False


def _check_ad_contribution_semantic_binding(
    bundle: CaseBundle,
    ad_id: str,
    val: float,
    evidence: str,
) -> str | None:
    """Ensure value_usd is semantically bound to ad_id as a contribution (not swapped or a booking price)."""
    ev_norm = _norm(evidence)
    # Case A: Evidence is from an ad_limits row for this ad_id
    for (_, lim_ad_id), lim in bundle.ad_limits.items():
        if lim_ad_id == ad_id and ev_norm in _norm(lim.reason):
            m_c = re.search(r"contribution is \$(\d+(?:\.\d+)?)\s+per qualifying order", _norm(lim.reason))
            if m_c and abs(float(m_c.group(1)) - val) > 1e-4:
                return f"Contribution {val} does not match ad_limits contribution {m_c.group(1)} for {ad_id}"
            return None

    # Case B: Evidence is from request.question -> check "$X ... for ad_id" bindings
    q_norm = _norm(bundle.request.question)
    if ev_norm in q_norm:
        bindings = re.findall(r"\$(\d+(?:\.\d+)?)\s+(?:per qualifying unit\s+)?for\s+(ad_\d+)", ev_norm)
        if bindings:
            bound_for_ad = [float(v) for v, aid in bindings if aid == ad_id]
            if not bound_for_ad:
                return f"Evidence does not bind any contribution to {ad_id}"
            if all(abs(v - val) > 1e-4 for v in bound_for_ad):
                return f"Contribution {val} does not match bound value {bound_for_ad} for {ad_id}"
            return None
        # Fallback: ad_id must at least appear in evidence if ad_id is mentioned in question
        if re.search(r"\bad_\d+\b", ev_norm) and not re.search(rf"\b{re.escape(ad_id)}\b", ev_norm):
            return f"Evidence mentions other ad(s) but not {ad_id}"
    return None


def _check_reservation_semantic_binding(
    bundle: CaseBundle,
    ad_id: str,
    scope_id: str | None,
    res_price: float,
    evidence: str,
) -> str | None:
    """Ensure reservation_price_usd is bound to a booking/reservation price for ad_id, not a per-order contribution."""
    ev_norm = _norm(evidence)
    for (lim_scope_id, lim_ad_id), lim in bundle.ad_limits.items():
        if lim_ad_id == ad_id and (scope_id is None or scope_id == lim_scope_id):
            if ev_norm in _norm(lim.reason):
                m_res = re.search(r"full \$(\d+(?:\.\d+)?)\s+booking", _norm(lim.reason))
                if m_res and abs(float(m_res.group(1)) - res_price) > 1e-4:
                    return f"Reservation price {res_price} does not match booking price {m_res.group(1)} for {ad_id}"
                if lim.max_spend_usd is not None and abs(lim.max_spend_usd - res_price) > 1e-4:
                    return f"Reservation price {res_price} does not match ad_limits.max_spend_usd {lim.max_spend_usd}"
                return None
    return "Reservation option not grounded in matching ad_limits record for entity_ref"


def _validate_structured_date_evidence(
    bundle: CaseBundle,
    ev: StructuredEvidenceRef,
    expected_date: str,
    required_entity_ref: str | None = None,
    required_scope_id: str | None = None,
) -> str | None:
    """Strictly authorize and verify structured metadata date evidence against CaseBundle."""
    req = bundle.request
    raw_field = ev.source_field.strip()
    if ev.extracted_value != expected_date:
        return f"Structured extracted_value '{ev.extracted_value}' != '{expected_date}'"
    if required_entity_ref is not None and ev.entity_ref is not None and ev.entity_ref != required_entity_ref:
        return f"Structured entity_ref '{ev.entity_ref}' != '{required_entity_ref}'"

    try:
        date.fromisoformat(expected_date)
    except ValueError:
        return f"Invalid ISO date '{expected_date}'"

    if raw_field in {"request.as_of", "as_of"}:
        if ev.source_record_id != req.case_id:
            return f"Unauthorized source_record_id '{ev.source_record_id}' for as_of"
        if req.as_of != expected_date:
            return f"as_of '{expected_date}' != case as_of '{req.as_of}'"
        ev.source_field = "request.as_of"
        return None

    if raw_field in {"request.decision_deadline", "decision_deadline"}:
        if ev.source_record_id != req.case_id:
            return f"Unauthorized source_record_id '{ev.source_record_id}' for decision_deadline"
        if req.decision_deadline != expected_date:
            return f"decision_deadline '{expected_date}' != case decision_deadline '{req.decision_deadline}'"
        ev.source_field = "request.decision_deadline"
        return None

    if raw_field in {"ad_limits.effective_on", "effective_on"}:
        target_entity = required_entity_ref or ev.entity_ref
        case_scopes = {s.scope_id for s in bundle.scopes if s.case_id == req.case_id}
        for (lim_scope_id, lim_ad_id), lim in bundle.ad_limits.items():
            if lim.limit_id == ev.source_record_id:
                if lim_scope_id not in case_scopes:
                    return f"ad_limits record '{ev.source_record_id}' scope '{lim_scope_id}' not in case"
                if required_scope_id is not None and lim_scope_id != required_scope_id:
                    return f"ad_limits record '{ev.source_record_id}' scope '{lim_scope_id}' != '{required_scope_id}'"
                if target_entity is not None and lim_ad_id != target_entity:
                    return f"ad_limits record '{ev.source_record_id}' belongs to '{lim_ad_id}', not '{target_entity}'"
                if lim.effective_on != expected_date:
                    return f"ad_limits.effective_on '{lim.effective_on}' != '{expected_date}'"
                if lim.effective_on > req.as_of:
                    return f"Effective date {expected_date} is after as_of {req.as_of}"
                ev.source_field = "ad_limits.effective_on"
                return None
        return f"Fabricated or unauthorized ad_limits source_record_id '{ev.source_record_id}'"

    return f"Unauthorized structured field '{ev.source_field}'"


def validate_nl_extractions(
    bundle: CaseBundle,
    raw_extraction: NLInstructionExtraction,
) -> ValidatedNLParams:
    """Deterministically validate NL extractions against CaseBundle; reject unverified/ambiguous/swapped items."""
    ext = raw_extraction.model_copy(deep=True)
    req = bundle.request
    campaign_ads = {a.ad_id for a in bundle.ads if a.ad_source == "campaign"}
    case_scopes = {s.scope_id for s in bundle.scopes if s.case_id == req.case_id}

    verified_contribs: dict[str, float] = {}
    seen_contrib_vals: dict[str, set[float]] = {}
    all_proposed_vals: dict[str, set[float]] = {}
    for item in ext.per_ad_contributions:
        all_proposed_vals.setdefault(item.entity_ref, set()).add(item.value_usd)
    verified_res_prices: dict[str, float] = {}
    provenance: list[dict] = []
    rejected: list[dict] = []

    # 1. Validate per-ad signed contribution values
    for item in ext.per_ad_contributions:
        reason: str | None = None
        auth_texts = _authorized_texts_for_entity(bundle, item.entity_ref)
        if len(all_proposed_vals.get(item.entity_ref, set())) > 1:
            reason = f"Conflicting contribution values proposed for {item.entity_ref}"
        elif item.confidence == "AMBIGUOUS":
            reason = "Ambiguous financial contribution rejected"
        elif item.entity_ref not in campaign_ads:
            reason = f"Unauthorized or non-campaign ad_id '{item.entity_ref}'"
        elif not _evidence_exists(item.original_text_evidence, auth_texts):
            reason = "Original text evidence not found in authorized case records for entity_ref"
        elif not _number_in_text(item.value_usd, item.original_text_evidence):
            reason = f"Contribution {item.value_usd} not grounded in cited evidence"
        elif req.incentive_cost_usd is not None and abs(item.value_usd - req.incentive_cost_usd) < 1e-4 and "incentive" in _norm(item.original_text_evidence) and "contribution is" not in _norm(item.original_text_evidence):
            reason = "Incentive cost misclassified as signed contribution"
        else:
            reason = _check_ad_contribution_semantic_binding(bundle, item.entity_ref, item.value_usd, item.original_text_evidence)

        if reason is None and item.effective_date is not None:
            try:
                date.fromisoformat(item.effective_date)
                if item.effective_date > req.as_of:
                    reason = f"Effective date {item.effective_date} is after as_of {req.as_of}"
                else:
                    prose_dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", item.original_text_evidence)
                    prose_has_date = item.effective_date in prose_dates or item.effective_date in req.question
                    if prose_dates and item.effective_date not in prose_dates:
                        reason = f"Effective date {item.effective_date} conflicts with prose dates {prose_dates}"
                    elif item.effective_date_evidence is not None:
                        # Rule B / C: validate structured evidence (and if prose also had a date, both must agree)
                        reason = _validate_structured_date_evidence(
                            bundle,
                            item.effective_date_evidence,
                            item.effective_date,
                            required_entity_ref=item.entity_ref,
                        )
                    elif not prose_has_date:
                        reason = f"Effective date {item.effective_date} not grounded in authorized prose or structured evidence"
            except ValueError:
                reason = f"Invalid effective_date '{item.effective_date}'"

        if reason:
            item.validation_status = "REJECTED"
            item.rejection_reason = reason
            rejected.append({"field": "per_ad_contributions", "entity_ref": item.entity_ref, "reason": reason})
        else:
            seen_contrib_vals.setdefault(item.entity_ref, set()).add(item.value_usd)
            if len(seen_contrib_vals[item.entity_ref]) > 1:
                verified_contribs.pop(item.entity_ref, None)
                item.validation_status = "REJECTED"
                item.rejection_reason = f"Conflicting contribution values for {item.entity_ref}"
                rejected.append({"field": "per_ad_contributions", "entity_ref": item.entity_ref, "reason": item.rejection_reason})
            else:
                item.validation_status = "VERIFIED"
                verified_contribs[item.entity_ref] = item.value_usd
                provenance.append(
                    {
                        "field": "per_ad_contributions",
                        "entity_ref": item.entity_ref,
                        "value": item.value_usd,
                        "evidence": item.original_text_evidence,
                    }
                )

    for item in ext.per_ad_contributions:
        if item.entity_ref in seen_contrib_vals and len(seen_contrib_vals[item.entity_ref]) > 1:
            item.validation_status = "REJECTED"
            item.rejection_reason = f"Conflicting contribution values for {item.entity_ref}"

    # 2. Validate reservation options
    for r_item in ext.reservation_options:
        reason = None
        auth_texts = _authorized_texts_for_entity(bundle, r_item.entity_ref)
        if r_item.confidence == "AMBIGUOUS":
            reason = "Ambiguous reservation price rejected"
        elif r_item.entity_ref not in campaign_ads:
            reason = f"Unauthorized or non-campaign ad_id '{r_item.entity_ref}'"
        elif r_item.scope_id is not None and r_item.scope_id not in case_scopes:
            reason = f"Unauthorized scope_id '{r_item.scope_id}'"
        elif not _evidence_exists(r_item.original_text_evidence, auth_texts):
            reason = "Reservation evidence not found in authorized case records for entity_ref"
        elif not _number_in_text(r_item.reservation_price_usd, r_item.original_text_evidence):
            reason = f"Reservation price {r_item.reservation_price_usd} not grounded in evidence"
        elif r_item.reservation_price_usd <= 0:
            reason = "Non-positive reservation price"
        else:
            reason = _check_reservation_semantic_binding(
                bundle, r_item.entity_ref, r_item.scope_id, r_item.reservation_price_usd, r_item.original_text_evidence
            )

        if reason:
            r_item.validation_status = "REJECTED"
            r_item.rejection_reason = reason
            rejected.append({"field": "reservation_options", "entity_ref": r_item.entity_ref, "reason": reason})
        else:
            r_item.validation_status = "VERIFIED"
            verified_res_prices[r_item.entity_ref] = r_item.reservation_price_usd
            provenance.append(
                {
                    "field": "reservation_options",
                    "entity_ref": r_item.entity_ref,
                    "value": r_item.reservation_price_usd,
                    "evidence": r_item.original_text_evidence,
                }
            )

    # 3. Validate incentive rule
    apply_incentive = True
    if ext.incentive_rule is not None:
        inc = ext.incentive_rule
        auth_texts = _authorized_texts_for_entity(bundle, inc.entity_ref)
        if inc.confidence == "AMBIGUOUS" or not _evidence_exists(inc.original_text_evidence, auth_texts):
            inc.validation_status = "REJECTED"
            inc.rejection_reason = "Incentive rule ambiguous or ungrounded"
            rejected.append({"field": "incentive_rule", "reason": inc.rejection_reason})
        elif req.incentive_cost_usd is not None and inc.incentive_cost_usd is not None and abs(inc.incentive_cost_usd - req.incentive_cost_usd) > 1e-4:
            inc.validation_status = "REJECTED"
            inc.rejection_reason = f"Incentive {inc.incentive_cost_usd} conflicts with request {req.incentive_cost_usd}"
            rejected.append({"field": "incentive_rule", "reason": inc.rejection_reason})
        elif "subtract the per-order incentive" in _norm(req.question) and not inc.apply_incentive_subtraction:
            inc.validation_status = "REJECTED"
            inc.rejection_reason = "Request requires subtracting per-order incentive"
            rejected.append({"field": "incentive_rule", "reason": inc.rejection_reason})
        else:
            inc.validation_status = "VERIFIED"
            apply_incentive = inc.apply_incentive_subtraction

    # 4. Validate non-financial constraints
    auth_all = _authorized_texts_for_entity(bundle, None)
    for rule_list, fname in (
        (ext.required_markets, "required_markets"),
        (ext.creative_instructions, "creative_instructions"),
        (ext.comparison_requirements, "comparison_requirements"),
    ):
        for r in rule_list:
            if r.entity_ref is not None and r.entity_ref not in campaign_ads and r.entity_ref not in case_scopes:
                r.validation_status = "REJECTED"
                r.rejection_reason = f"Unauthorized entity_ref '{r.entity_ref}'"
                rejected.append({"field": fname, "entity_ref": r.entity_ref, "reason": r.rejection_reason})
            elif not _evidence_exists(r.original_text_evidence, auth_all):
                r.validation_status = "REJECTED"
                r.rejection_reason = "Evidence not found in authorized case records"
                rejected.append({"field": fname, "reason": r.rejection_reason})
            else:
                r.validation_status = "VERIFIED"

    if ext.test_fees is not None:
        tf = ext.test_fees
        if tf.confidence == "AMBIGUOUS" or not _evidence_exists(tf.original_text_evidence, auth_all):
            tf.validation_status = "REJECTED"
            tf.rejection_reason = "Test fees ambiguous or ungrounded"
            rejected.append({"field": "test_fees", "reason": tf.rejection_reason})
        else:
            tf.validation_status = "VERIFIED"

    for d_item in ext.dates:
        try:
            date.fromisoformat(d_item.date_iso)
        except ValueError:
            d_item.validation_status = "REJECTED"
            d_item.rejection_reason = f"Invalid ISO date '{d_item.date_iso}'"
            rejected.append({"field": "dates", "reason": d_item.rejection_reason})
            continue

        has_prose = bool(d_item.original_text_evidence.strip())
        has_struct = d_item.structured_evidence is not None
        prose_dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", d_item.original_text_evidence) if has_prose else []
        prose_authorized = has_prose and _evidence_exists(d_item.original_text_evidence, auth_all)
        prose_ok = prose_authorized and (d_item.date_iso in prose_dates)
        # Contradictory if prose explicitly cites different ISO date(s) than date_iso
        prose_contradicts = bool(prose_dates) and (d_item.date_iso not in prose_dates)

        if has_prose and has_struct:
            struct_err = _validate_structured_date_evidence(
                bundle,
                d_item.structured_evidence,  # type: ignore[arg-type]
                d_item.date_iso,
                required_entity_ref=d_item.entity_ref,
            )
            if prose_contradicts:
                d_item.validation_status = "REJECTED"
                d_item.rejection_reason = f"Prose date evidence {prose_dates} conflicts with {d_item.date_iso}"
                rejected.append({"field": "dates", "reason": d_item.rejection_reason})
            elif struct_err:
                d_item.validation_status = "REJECTED"
                d_item.rejection_reason = struct_err
                rejected.append({"field": "dates", "reason": struct_err})
            else:
                # Incomplete prose (no conflicting date) + valid structured evidence -> ACCEPTED
                d_item.validation_status = "VERIFIED"
        elif has_struct:
            struct_err = _validate_structured_date_evidence(
                bundle,
                d_item.structured_evidence,  # type: ignore[arg-type]
                d_item.date_iso,
                required_entity_ref=d_item.entity_ref,
            )
            if struct_err:
                d_item.validation_status = "REJECTED"
                d_item.rejection_reason = struct_err
                rejected.append({"field": "dates", "reason": struct_err})
            else:
                d_item.validation_status = "VERIFIED"
        elif prose_ok:
            d_item.validation_status = "VERIFIED"
        else:
            d_item.validation_status = "REJECTED"
            d_item.rejection_reason = "Date evidence not found in authorized case records"
            rejected.append({"field": "dates", "reason": d_item.rejection_reason})

    if ext.min_confirmed_outcomes is not None:
        mo = ext.min_confirmed_outcomes
        if mo.confidence == "AMBIGUOUS" or not _evidence_exists(mo.original_text_evidence, auth_all):
            mo.validation_status = "REJECTED"
            mo.rejection_reason = "Min confirmed outcomes ambiguous or ungrounded"
        else:
            mo.validation_status = "VERIFIED"

    reservation_mode = bool(ext.reservation_mode and len(verified_res_prices) > 0)
    incentive_rule_verified = (req.incentive_cost_usd is None) or (
        ext.incentive_rule is not None and ext.incentive_rule.validation_status == "VERIFIED"
    )

    return ValidatedNLParams(
        per_ad_contributions=verified_contribs,
        reservation_mode=reservation_mode,
        reservation_prices=verified_res_prices,
        apply_incentive_subtraction=apply_incentive,
        incentive_rule_verified=incentive_rule_verified,
        validated_extraction=ext,
        provenance=provenance,
        rejected_items=rejected,
    )
