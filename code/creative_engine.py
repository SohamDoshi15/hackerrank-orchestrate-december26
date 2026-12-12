from __future__ import annotations

import math
import re
from collections import defaultdict
from datetime import date, timedelta

from scipy.stats import fisher_exact, norm

from models import (
    ABArmSummary,
    ABComparisonSummary,
    CaseBundle,
    CreativeEvidenceSummary,
    ExperimentStatus,
    MetricStatus,
    StatisticalClassification,
    TestFeasibilitySummary,
    VideoSegmentSummary,
)
from nl_schema import ValidatedNLParams


def _ms_to_mmss(ms: int) -> str:
    sec = ms // 1000
    return f"{sec // 60:02d}:{sec % 60:02d}"


def _two_proportion_test(k1: int, n1: int, k2: int, n2: int) -> tuple[str | None, float | None]:
    """Run two-proportion z-test if all expected counts >= 5, Fisher's exact if min(n1,n2) >= 5, else None."""
    if n1 < 5 or n2 < 5 or k1 < 0 or k2 < 0 or k1 > n1 or k2 > n2:
        return None, None
    total = n1 + n2
    tot_k = k1 + k2
    tot_fail = total - tot_k
    if tot_k == 0 or tot_fail == 0:
        return None, None

    expected = [
        n1 * tot_k / total,
        n1 * tot_fail / total,
        n2 * tot_k / total,
        n2 * tot_fail / total,
    ]
    if all(e >= 5.0 for e in expected):
        p_pool = tot_k / total
        se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
        if se <= 0:
            return None, None
        z = ((k1 / n1) - (k2 / n2)) / se
        p_val = float(2.0 * norm.sf(abs(z)))
        return "two_proportion_z_test", round(p_val, 6)

    _, p_val = fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="two-sided")
    return "fishers_exact_test", round(float(p_val), 6)


def _detect_confounding(changed_texts: list[str]) -> tuple[bool, list[str]]:
    factors: list[str] = []
    joined = " ".join(changed_texts).lower()
    if re.search(r"changed in both .+ and ", joined) or "multiple" in joined:
        factors.append("Multiple creative elements varied simultaneously")
    return bool(factors), factors


def _build_ab_comparisons(bundle: CaseBundle) -> list[ABComparisonSummary]:
    req = bundle.request
    del_map = {d.delivery_id: d for d in bundle.deliveries}
    by_comp: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for ab in bundle.ab_tests:
        if ab.reported_on <= req.as_of:
            by_comp[ab.comparison_id][ab.arm_id].append(ab)

    summaries: list[ABComparisonSummary] = []
    for comp_id in sorted(by_comp.keys()):
        arms_dict = by_comp[comp_id]
        arm_summaries: list[ABArmSummary] = []
        assign_texts: list[str] = []
        changed_texts: list[str] = []

        for arm_id in sorted(arms_dict.keys()):
            recs = arms_dict[arm_id]
            assign_texts.extend(r.assignment_method for r in recs)
            changed_texts.extend(r.changed_element for r in recs)
            dids = sorted({r.delivery_id for r in recs})
            deliveries = [del_map[d] for d in dids if d in del_map]
            ad_ids = sorted({d.ad_id for d in deliveries})
            impr = sum(d.impressions for d in deliveries)
            clicks = sum(d.clicks for d in deliveries)
            spend = round(sum(d.spend_usd for d in deliveries), 2)

            # Outcome aggregation
            out_snaps = [bundle.outcomes.get(d) for d in dids]
            p_status: MetricStatus
            qo: int | None = None
            cpo: float | None = None
            meas_defs = {o.measurement_definition for o in out_snaps if o is not None and o.measurement_definition}
            meas_def = next(iter(meas_defs)) if len(meas_defs) == 1 else ("MIXED" if len(meas_defs) > 1 else None)

            if not deliveries or any(o is None for o in out_snaps):
                has_p = any(
                    o is not None and o.count is None and o.settles_on is not None and o.settles_on > req.as_of
                    for o in out_snaps
                )
                p_status = "pending" if has_p else "unavailable"
            elif any(o is not None and o.count is None for o in out_snaps):
                has_p = any(
                    o is not None and o.count is None and o.settles_on is not None and o.settles_on > req.as_of
                    for o in out_snaps
                )
                p_status = "pending" if has_p else "unavailable"
            else:
                qo = sum(o.count for o in out_snaps if o is not None and o.count is not None)
                if qo > 0:
                    p_status = "confirmed"
                    cpo = round(spend / qo, 2)
                else:
                    p_status = "unavailable"

            # Secondary aggregation
            sec_snaps = [bundle.secondary_reports.get(d) for d in dids]
            s_status: MetricStatus
            s_num: int | None = None
            s_den: int | None = None
            s_rate: float | None = None
            meets: bool | None = None
            win_set = {s.window_days for s in sec_snaps if s is not None}
            win_days = next(iter(win_set)) if len(win_set) == 1 else None

            if not deliveries or any(s is None for s in sec_snaps):
                has_p = any(
                    s is not None and s.numerator is None and s.settles_on is not None and s.settles_on > req.as_of
                    for s in sec_snaps
                )
                s_status = "pending" if has_p else "unavailable"
            elif any(s is not None and s.numerator is None for s in sec_snaps):
                has_p = any(
                    s is not None and s.numerator is None and s.settles_on is not None and s.settles_on > req.as_of
                    for s in sec_snaps
                )
                s_status = "pending" if has_p else "unavailable"
            elif any(s is not None and (s.denominator is None or s.denominator <= 0) for s in sec_snaps):
                s_status = "unavailable"
            else:
                s_num = sum(s.numerator for s in sec_snaps if s is not None and s.numerator is not None)
                s_den = sum(s.denominator for s in sec_snaps if s is not None and s.denominator is not None)
                s_rate = round((s_num / s_den) * 100.0, 2)
                s_status = "confirmed"
                meets = (s_rate <= req.secondary_limit_pct) if req.secondary_operator == "<=" else (s_rate >= req.secondary_limit_pct)

            arm_summaries.append(
                ABArmSummary(
                    arm_id=arm_id,
                    ad_ids=ad_ids,
                    delivery_ids=dids,
                    impressions=impr,
                    clicks=clicks,
                    spend_usd=spend,
                    qualifying_outcomes=qo,
                    cost_per_outcome=cpo,
                    primary_status=p_status,
                    secondary_numerator=s_num,
                    secondary_denominator=s_den,
                    secondary_rate_pct=s_rate,
                    secondary_status=s_status,
                    meets_limit=meets,
                    window_days=win_days,
                    measurement_definition=meas_def,
                )
            )

        is_rand = all("random" in t.lower() for t in assign_texts) and bool(assign_texts)
        is_conf, conf_factors = _detect_confounding(changed_texts)

        wins = {a.window_days for a in arm_summaries if a.window_days is not None}
        windows_ok = len(wins) <= 1
        defs = {a.measurement_definition for a in arm_summaries if a.measurement_definition is not None}
        defs_ok = ("MIXED" not in defs) and len(defs) <= 1

        any_pending = any(a.primary_status == "pending" or a.secondary_status == "pending" for a in arm_summaries)
        any_unavail = any(a.primary_status == "unavailable" or a.secondary_status == "unavailable" for a in arm_summaries)

        exp_status: ExperimentStatus
        classification: StatisticalClassification
        stat_method: str | None = None
        p_val: float | None = None
        metric_tested: str | None = None

        if len(arm_summaries) < 2:
            exp_status = "unavailable"
            classification = "inconclusive_or_unavailable"
        elif any_pending:
            exp_status = "pending_arm"
            classification = "inconclusive_or_unavailable"
        elif any_unavail:
            exp_status = "unavailable"
            classification = "inconclusive_or_unavailable"
        elif not windows_ok or not defs_ok:
            exp_status = "incompatible_design"
            classification = "inconclusive_or_unavailable"
        else:
            exp_status = "inconclusive_confounded" if is_conf else "completed"
            a0, a1 = arm_summaries[0], arm_summaries[1]
            # Neither delivery_report.impressions nor secondary_reports establishes independent user-level trials
            # (secondary_reports lacks unit-of-analysis / deduplication guarantees across all metrics).
            # Disable significance testing and preserve descriptive rates & observed differences only.
            stat_method = None
            p_val = None
            metric_tested = None
            if (a0.secondary_denominator or 0) < 5 or (a1.secondary_denominator or 0) < 5:
                classification = "insufficient_sample"
            else:
                classification = "observed_difference_only"

        summaries.append(
            ABComparisonSummary(
                comparison_id=comp_id,
                arms=arm_summaries,
                experiment_status=exp_status,
                classification=classification,
                is_randomized=is_rand,
                is_confounded=is_conf,
                confounding_factors=conf_factors,
                windows_comparable=windows_ok,
                definitions_comparable=defs_ok,
                statistical_method=stat_method,
                p_value=p_val,
                metric_tested=metric_tested,
            )
        )

    return summaries


def _build_video_segments(bundle: CaseBundle) -> list[VideoSegmentSummary]:
    del_map = {d.delivery_id: d for d in bundle.deliveries}
    out: list[VideoSegmentSummary] = []
    for v in bundle.video_metrics:
        if v.reported_on > bundle.request.as_of:
            continue
        d = del_map.get(v.delivery_id)
        if d is None:
            continue
        if v.playbacks_at_start > 0:
            ctr_100 = round((v.cta_clicks / v.playbacks_at_start) * 100.0, 2)
            comp_rate = round((v.playbacks_at_end / v.playbacks_at_start) * 100.0, 2)
        else:
            ctr_100 = None
            comp_rate = None
        out.append(
            VideoSegmentSummary(
                segment_report_id=v.segment_report_id,
                delivery_id=v.delivery_id,
                ad_id=d.ad_id,
                segment_start_ms=v.segment_start_ms,
                segment_end_ms=v.segment_end_ms,
                timestamp_range=f"{_ms_to_mmss(v.segment_start_ms)}–{_ms_to_mmss(v.segment_end_ms)}",
                playbacks_at_start=v.playbacks_at_start,
                playbacks_at_end=v.playbacks_at_end,
                cta_clicks=v.cta_clicks,
                cta_clicks_per_100_starts=ctr_100,
                completion_rate_pct=comp_rate,
            )
        )
    return out


def _build_test_feasibility(
    bundle: CaseBundle,
    unallocated_budget_usd: float,
    validated_nl: ValidatedNLParams | None,
) -> TestFeasibilitySummary:
    avail = round(float(unallocated_budget_usd), 2)
    if validated_nl is None:
        return TestFeasibilitySummary(available_for_test_usd=avail, fees_verified=False)

    ext = validated_nl.validated_extraction
    est_cost: float | None = None
    fees_verified = False
    if ext.test_fees is not None and ext.test_fees.validation_status == "VERIFIED":
        tf = ext.test_fees
        if tf.total_test_cost_usd is not None:
            est_cost = round(tf.total_test_cost_usd, 2)
            fees_verified = True
        elif tf.per_arm_cost_usd is not None:
            est_cost = round(2.0 * tf.per_arm_cost_usd + (tf.one_time_fee_usd or 0.0), 2)
            fees_verified = True

    fits_budget = (avail >= est_cost) if est_cost is not None else None

    min_out = (
        ext.min_confirmed_outcomes.value
        if ext.min_confirmed_outcomes is not None and ext.min_confirmed_outcomes.validation_status == "VERIFIED"
        else None
    )

    test_deadline: str | None = None
    fits_deadline: bool | None = None
    for d in ext.dates:
        if d.kind == "test_deadline" and d.validation_status == "VERIFIED":
            test_deadline = d.date_iso
            # Conservative check: at least 1 day delivery + max observed secondary window_days must fit by deadline
            max_win = max((s.window_days for s in bundle.secondary_reports.values()), default=0)
            earliest_settle = (date.fromisoformat(bundle.request.as_of) + timedelta(days=max_win + 1)).isoformat()
            fits_deadline = earliest_settle <= test_deadline
            break

    return TestFeasibilitySummary(
        estimated_cost_usd=est_cost,
        available_for_test_usd=avail,
        fits_budget=fits_budget,
        fits_deadline=fits_deadline,
        min_outcomes_required=min_out,
        test_deadline=test_deadline,
        fees_verified=fees_verified,
    )


def build_creative_evidence(
    bundle: CaseBundle,
    unallocated_budget_usd: float,
    validated_nl: ValidatedNLParams | None = None,
) -> CreativeEvidenceSummary:
    """Deterministically aggregate A/B experiments, video segments, and test feasibility without modifying allocations."""
    return CreativeEvidenceSummary(
        ab_comparisons=_build_ab_comparisons(bundle),
        video_segments=_build_video_segments(bundle),
        test_feasibility=_build_test_feasibility(bundle, unallocated_budget_usd, validated_nl),
    )
