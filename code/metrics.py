from __future__ import annotations

import math
from collections import defaultdict
from datetime import date, timedelta

from models import (
    AdLimitSnapshot,
    AdRecord,
    CandidateMetrics,
    CaseBundle,
    DeliveryRecord,
    MetricStatus,
    PrimaryMetricResult,
    ScopeRecord,
    SecondaryMetricResult,
)


def _add_days(iso_date: str, days: int) -> str:
    return (date.fromisoformat(iso_date) + timedelta(days=days)).isoformat()


def _effective_ad_cap(limit: AdLimitSnapshot | None) -> float | None:
    if limit is None:
        return None
    if limit.remaining_capacity is not None and limit.remaining_capacity == 0:
        return 0.0
    return limit.max_spend_usd


def compute_case_candidates(
    bundle: CaseBundle,
    per_ad_contributions: dict[str, float] | None = None,
    reservation_mode: bool = False,
    reservation_prices: dict[str, float] | None = None,
    incentive_rule_verified: bool = True,
) -> list[CandidateMetrics]:
    """Deterministically compute primary, secondary, and cap metrics per (ad_id, scope_id)."""
    req = bundle.request
    ad_map: dict[str, AdRecord] = {a.ad_id: a for a in bundle.ads}
    scope_map: dict[str, ScopeRecord] = {s.scope_id: s for s in bundle.scopes}

    grouped: dict[tuple[str, str], list[DeliveryRecord]] = defaultdict(list)
    for d in bundle.deliveries:
        grouped[(d.ad_id, d.scope_id)].append(d)

    results: list[CandidateMetrics] = []
    for (ad_id, scope_id) in sorted(grouped.keys()):
        deliveries = grouped[(ad_id, scope_id)]
        ad = ad_map.get(ad_id)
        scope = scope_map.get(scope_id)
        if ad is None or scope is None:
            continue

        spend_usd = round(sum(d.spend_usd for d in deliveries), 2)
        dids = [d.delivery_id for d in deliveries]

        # --- Primary Outcome Aggregation ---
        out_snaps = [bundle.outcomes.get(did) for did in dids]
        out_ids = [o.report_id for o in out_snaps if o is not None]

        primary_status: MetricStatus
        qualifying_outcomes: int | None = None
        projected_outcomes: int | None = None

        if any(o is None for o in out_snaps):
            has_pending = any(
                o is not None and o.count is None and o.settles_on is not None and o.settles_on > req.as_of
                for o in out_snaps
            )
            primary_status = "pending" if has_pending else "unavailable"
        elif any(o is not None and o.count is None for o in out_snaps):
            has_future_settle = any(
                o is not None and o.count is None and o.settles_on is not None and o.settles_on > req.as_of
                for o in out_snaps
            )
            primary_status = "pending" if has_future_settle else "unavailable"
        else:
            qualifying_outcomes = sum(o.count for o in out_snaps if o is not None and o.count is not None)
            primary_status = "confirmed"

        primary_unit = "count" if req.objective == "max_confirmed_outcomes" else "USD"
        primary_value: float | int | None = None
        res_price_stored: float | None = None

        if primary_status == "confirmed" and qualifying_outcomes is not None:
            if req.objective == "cost_per_outcome":
                if qualifying_outcomes <= 0:
                    primary_status = "unavailable"
                    primary_value = None
                else:
                    primary_value = round(spend_usd / qualifying_outcomes, 2)
            elif req.objective == "max_confirmed_outcomes":
                primary_value = qualifying_outcomes
            elif req.objective == "net_value":
                unit_val = (
                    per_ad_contributions.get(ad_id)
                    if per_ad_contributions and ad_id in per_ad_contributions
                    else req.outcome_value_usd
                )
                if unit_val is None or (req.incentive_cost_usd is not None and not incentive_rule_verified):
                    primary_status = "unavailable"
                    primary_value = None
                elif reservation_mode:
                    res_price = (
                        reservation_prices.get(ad_id, req.budget_usd)
                        if reservation_prices
                        else req.budget_usd
                    )
                    res_price_stored = res_price
                    if spend_usd <= 0:
                        primary_status = "unavailable"
                    else:
                        projected_outcomes = math.floor(res_price * (qualifying_outcomes / spend_usd))
                        inc = req.incentive_cost_usd or 0.0
                        primary_value = round(projected_outcomes * (unit_val - inc) - res_price, 2)
                        primary_status = "projected"
                else:
                    inc = req.incentive_cost_usd or 0.0
                    primary_value = round(qualifying_outcomes * (unit_val - inc) - spend_usd, 2)

        # --- Secondary Metric Aggregation (pool numerators & denominators before dividing) ---
        sec_snaps = [bundle.secondary_reports.get(did) for did in dids]
        sec_ids = [s.report_id for s in sec_snaps if s is not None]

        sec_status: MetricStatus
        sec_num: int | None = None
        sec_den: int | None = None
        sec_val: float | None = None
        meets_limit: bool | None = None

        if any(s is None for s in sec_snaps):
            has_pending = any(
                s is not None and s.numerator is None and s.settles_on is not None and s.settles_on > req.as_of
                for s in sec_snaps
            )
            sec_status = "pending" if has_pending else "unavailable"
        elif any(s is not None and s.numerator is None for s in sec_snaps):
            has_future_settle = any(
                s is not None and s.numerator is None and s.settles_on is not None and s.settles_on > req.as_of
                for s in sec_snaps
            )
            sec_status = "pending" if has_future_settle else "unavailable"
            dens = [s.denominator for s in sec_snaps if s is not None and s.denominator is not None]
            if len(dens) == len(sec_snaps):
                sec_den = sum(dens)
        elif any(s is not None and (s.denominator is None or s.denominator <= 0) for s in sec_snaps):
            sec_status = "unavailable"
        else:
            sec_num = sum(s.numerator for s in sec_snaps if s is not None and s.numerator is not None)
            sec_den = sum(s.denominator for s in sec_snaps if s is not None and s.denominator is not None)
            if sec_den <= 0:
                sec_status = "unavailable"
            else:
                is_partial = any(
                    s is not None
                    and (
                        (s.settles_on is not None and s.settles_on > req.as_of)
                        or (s.settles_on is None and _add_days(d.delivery_date, s.window_days) > req.as_of)
                    )
                    for d, s in zip(deliveries, sec_snaps)
                )
                sec_val = round((sec_num / sec_den) * 100.0, 2)
                if is_partial:
                    sec_status = "partial_window"
                    meets_limit = None
                else:
                    sec_status = "confirmed"
                    if req.secondary_operator == "<=":
                        meets_limit = sec_val <= req.secondary_limit_pct
                    else:
                        meets_limit = sec_val >= req.secondary_limit_pct

        ad_limit = bundle.ad_limits.get((scope_id, ad_id))
        ad_cap = _effective_ad_cap(ad_limit)
        scope_cap = scope.max_spend_usd
        caps = [c for c in (scope_cap, ad_cap, req.budget_usd) if c is not None]
        effective_cap = min(caps) if caps else req.budget_usd

        results.append(
            CandidateMetrics(
                ad_variant_id=ad_id,
                scope_id=scope_id,
                spend_usd=spend_usd,
                qualifying_outcomes=qualifying_outcomes,
                primary=PrimaryMetricResult(
                    name=req.objective,
                    value=primary_value,
                    unit=primary_unit,  # type: ignore[arg-type]
                    status=primary_status,
                ),
                secondary=SecondaryMetricResult(
                    name=req.secondary_metric,
                    value=sec_val,
                    numerator=sec_num,
                    denominator=sec_den,
                    status=sec_status,
                    operator=req.secondary_operator,
                    limit=req.secondary_limit_pct,
                    meets_limit=meets_limit,
                ),
                eligible=(scope.eligible == 1),
                ad_source=ad.ad_source,
                scope_max_spend_usd=scope_cap,
                ad_max_spend_usd=ad_cap,
                effective_cap_usd=effective_cap,
                delivery_ids=dids,
                outcome_report_ids=out_ids,
                secondary_report_ids=sec_ids,
                ad_limit_id=ad_limit.limit_id if ad_limit else None,
                projected_outcomes=projected_outcomes,
                is_reservation_option=reservation_mode,
                reservation_price_usd=res_price_stored,
            )
        )

    return results
