from __future__ import annotations

from models import AllocationItem, CandidateMetrics, RequestRecord, ScopeRef


def _rank_key(c: CandidateMetrics, objective: str) -> tuple:
    if objective == "cost_per_outcome":
        # Lower cost per outcome is better; tie-break on higher outcomes, then deterministic IDs
        val = float(c.primary.value) if c.primary.value is not None else float("inf")
        outcomes = -(c.qualifying_outcomes or 0)
        return (val, outcomes, c.scope_id, c.ad_variant_id)

    if objective == "net_value":
        # Higher net_value per dollar of observed spend is better (verified in case_12)
        nv = float(c.primary.value) if c.primary.value is not None else float("-inf")
        roi_per_dollar = nv / c.spend_usd if c.spend_usd > 0 else float("-inf")
        return (-roi_per_dollar, -nv, c.scope_id, c.ad_variant_id)

    # max_confirmed_outcomes: higher outcomes per dollar, then higher outcomes
    outcomes = float(c.qualifying_outcomes or 0)
    eff = outcomes / c.spend_usd if c.spend_usd > 0 else float("-inf")
    return (-eff, -outcomes, c.scope_id, c.ad_variant_id)


def allocate_budget(
    request: RequestRecord,
    candidates: list[CandidateMetrics],
) -> tuple[list[AllocationItem], float]:
    """Deterministic Python budget allocator enforcing eligibility, secondary limits, and shared scope caps."""
    budget = request.budget_usd
    if budget <= 0:
        return [], 0.0

    # Mutually-exclusive full-budget reservation path (projected net_value cases)
    if any(c.is_reservation_option for c in candidates):
        passing_res = [
            c
            for c in candidates
            if c.is_reservation_option
            and c.eligible
            and c.ad_source == "campaign"
            and c.primary.status == "projected"
            and c.primary.value is not None
            and float(c.primary.value) > 0
            and c.secondary.status == "confirmed"
            and c.secondary.meets_limit is True
            and (c.reservation_price_usd if c.reservation_price_usd is not None else budget) <= budget
            and (
                c.effective_cap_usd is None
                or c.effective_cap_usd >= (c.reservation_price_usd if c.reservation_price_usd is not None else budget)
            )
        ]
        if not passing_res:
            unalloc = int(budget) if float(budget).is_integer() else round(budget, 2)
            return [], unalloc
        best = min(
            passing_res,
            key=lambda c: (-float(c.primary.value or 0), c.scope_id, c.ad_variant_id),
        )
        res_price = best.reservation_price_usd if best.reservation_price_usd is not None else budget
        alloc_amt = int(res_price) if float(res_price).is_integer() else round(res_price, 2)
        rem = round(budget - res_price, 2)
        unalloc = int(rem) if float(rem).is_integer() else rem
        return [
            AllocationItem(
                ad_variant_id=best.ad_variant_id,
                scope=ScopeRef(scope_id=best.scope_id),
                allocation_usd=alloc_amt,
            )
        ], unalloc

    # Standard confirmed-performance allocation path
    passing = [
        c
        for c in candidates
        if c.eligible
        and c.ad_source == "campaign"
        and c.primary.status == "confirmed"
        and c.primary.value is not None
        and c.secondary.status == "confirmed"
        and c.secondary.meets_limit is True
    ]
    passing.sort(key=lambda c: _rank_key(c, request.objective))

    remaining_budget = float(budget)
    remaining_scope_cap: dict[str, float] = {}
    for c in candidates:
        if c.scope_id not in remaining_scope_cap and c.scope_max_spend_usd is not None:
            remaining_scope_cap[c.scope_id] = float(c.scope_max_spend_usd)

    allocations: list[AllocationItem] = []
    for c in passing:
        if remaining_budget <= 0:
            break
        caps = [remaining_budget]
        if c.scope_id in remaining_scope_cap:
            caps.append(remaining_scope_cap[c.scope_id])
        if c.ad_max_spend_usd is not None:
            caps.append(float(c.ad_max_spend_usd))

        amt = min(caps)
        if amt <= 0:
            continue

        amt_clean = int(amt) if float(amt).is_integer() else round(amt, 2)
        allocations.append(
            AllocationItem(
                ad_variant_id=c.ad_variant_id,
                scope=ScopeRef(scope_id=c.scope_id),
                allocation_usd=amt_clean,
            )
        )
        remaining_budget = round(remaining_budget - amt, 2)
        if c.scope_id in remaining_scope_cap:
            remaining_scope_cap[c.scope_id] = round(remaining_scope_cap[c.scope_id] - amt, 2)

    unallocated = int(remaining_budget) if float(remaining_budget).is_integer() else round(remaining_budget, 2)
    return allocations, unallocated
