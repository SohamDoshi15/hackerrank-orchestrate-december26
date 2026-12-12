from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Literal

from scipy.stats import fisher_exact, norm

from models import (
    CaseBundle,
    ClaimValidationFinding,
    CreativeEvidenceSummary,
    StatisticalClassification,
    ValidatedSynthesis,
)
from nl_schema import LLMCaseInterpretation, SynthesisResponse


_CAUSAL_WORDS = re.compile(r"\b(caused|because of|due to|proves that|drove the lift)\b", re.IGNORECASE)
_STAT_WORDS = re.compile(r"\b(statistically significant|p\s*<|significant lift|significant improvement)\b", re.IGNORECASE)
_VISUAL_AUDIO_WORDS = re.compile(
    r"\b(phone shot|cup|wearing|background|shirt|bottle|audio|voiceover|music|spoken|sound|visual|shown in the image|opening scene)\b",
    re.IGNORECASE,
)
_AUDIO_ONLY_WORDS = re.compile(r"\b(audio|voiceover|music|spoken|sound|narrator)\b", re.IGNORECASE)


def _authorized_source_ids(bundle: CaseBundle) -> set[str]:
    ids: set[str] = {bundle.request.case_id, bundle.request.campaign_id}
    ids.update(a.ad_id for a in bundle.ads)
    ids.update(s.scope_id for s in bundle.scopes if s.case_id == bundle.request.case_id)
    ids.update(d.delivery_id for d in bundle.deliveries)
    ids.update(o.report_id for o in bundle.outcomes.values())
    ids.update(s.report_id for s in bundle.secondary_reports.values())
    ids.update(l.limit_id for l in bundle.ad_limits.values())
    ids.update(ab.comparison_id for ab in bundle.ab_tests)
    ids.update(v.segment_report_id for v in bundle.video_metrics)
    return ids


def _independent_p_value(k1: int, n1: int, k2: int, n2: int) -> float | None:
    if n1 < 5 or n2 < 5 or k1 < 0 or k2 < 0 or k1 > n1 or k2 > n2:
        return None
    total = n1 + n2
    tot_k = k1 + k2
    tot_fail = total - tot_k
    if tot_k == 0 or tot_fail == 0:
        return None
    expected = [n1 * tot_k / total, n1 * tot_fail / total, n2 * tot_k / total, n2 * tot_fail / total]
    if all(e >= 5.0 for e in expected):
        p_pool = tot_k / total
        se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
        if se <= 0:
            return None
        return round(float(2.0 * norm.sf(abs(((k1 / n1) - (k2 / n2)) / se))), 6)
    _, p_val = fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="two-sided")
    return round(float(p_val), 6)


def _independently_classify_comparisons(bundle: CaseBundle) -> dict[str, tuple[StatisticalClassification, float | None]]:
    """Independently recompute statistical classification & p-value directly from CaseBundle."""
    req = bundle.request
    del_map = {d.delivery_id: d for d in bundle.deliveries}
    by_comp: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for ab in bundle.ab_tests:
        if ab.reported_on <= req.as_of:
            by_comp[ab.comparison_id][ab.arm_id].append(ab)

    out: dict[str, tuple[StatisticalClassification, float | None]] = {}
    for comp_id, arms_dict in by_comp.items():
        if len(arms_dict) < 2:
            out[comp_id] = ("inconclusive_or_unavailable", None)
            continue
        assign_texts: list[str] = []
        changed_texts: list[str] = []
        arm_stats: list[tuple[int, int, int | None, int | None, int | None, str | None, bool, bool]] = []
        for arm_id in sorted(arms_dict.keys()):
            recs = arms_dict[arm_id]
            assign_texts.extend(r.assignment_method for r in recs)
            changed_texts.extend(r.changed_element for r in recs)
            dids = sorted({r.delivery_id for r in recs})
            dels = [del_map[d] for d in dids if d in del_map]
            impr = sum(d.impressions for d in dels)
            out_snaps = [bundle.outcomes.get(d) for d in dids]
            sec_snaps = [bundle.secondary_reports.get(d) for d in dids]
            ok_out = bool(dels) and all(o is not None and o.count is not None for o in out_snaps)
            ok_sec = bool(dels) and all(s is not None and s.numerator is not None and s.denominator is not None and s.denominator > 0 for s in sec_snaps)
            qo = sum(o.count for o in out_snaps if o is not None and o.count is not None) if ok_out else None
            s_num = sum(s.numerator for s in sec_snaps if s is not None and s.numerator is not None) if ok_sec else None
            s_den = sum(s.denominator for s in sec_snaps if s is not None and s.denominator is not None) if ok_sec else None
            wins = {s.window_days for s in sec_snaps if s is not None}
            defs = {o.measurement_definition for o in out_snaps if o is not None and o.measurement_definition}
            arm_stats.append((impr, qo or 0, qo, s_num, s_den, next(iter(defs)) if len(defs) == 1 else None, ok_out and ok_sec and (qo or 0) > 0, len(wins) <= 1 and len(defs) <= 1))

        if any(not a[6] or not a[7] for a in arm_stats):
            out[comp_id] = ("inconclusive_or_unavailable", None)
            continue
        wins_all = {s.window_days for d_list in arms_dict.values() for r in d_list for s in [bundle.secondary_reports.get(r.delivery_id)] if s is not None}
        defs_all = {o.measurement_definition for d_list in arms_dict.values() for r in d_list for o in [bundle.outcomes.get(r.delivery_id)] if o is not None and o.measurement_definition}
        if len(wins_all) > 1 or len(defs_all) > 1:
            out[comp_id] = ("inconclusive_or_unavailable", None)
            continue

        is_rand = all("random" in t.lower() for t in assign_texts) and bool(assign_texts)
        joined_ch = " ".join(changed_texts).lower()
        is_conf = bool(re.search(r"changed in both .+ and ", joined_ch) or "multiple" in joined_ch)

        a0, a1 = arm_stats[0], arm_stats[1]
        # Independent user-level trial independence is not established in secondary_reports or impressions.
        # Disable significance testing and classify as observed_difference_only (or insufficient_sample).
        if (a0[4] or 0) < 5 or (a1[4] or 0) < 5:
            out[comp_id] = ("insufficient_sample", None)
        else:
            out[comp_id] = ("observed_difference_only", None)
    return out


def _authorized_numbers_for_case(bundle: CaseBundle, summary: CreativeEvidenceSummary) -> set[float]:
    nums: set[float] = {
        float(bundle.request.budget_usd),
        float(bundle.request.secondary_limit_pct),
    }
    for d in bundle.deliveries:
        nums.update([float(d.spend_usd), float(d.impressions), float(d.clicks)])
    for o in bundle.outcomes.values():
        if o.count is not None:
            nums.add(float(o.count))
    for s in bundle.secondary_reports.values():
        if s.numerator is not None:
            nums.add(float(s.numerator))
        if s.denominator is not None:
            nums.add(float(s.denominator))
        if s.numerator is not None and s.denominator:
            nums.add(round((s.numerator / s.denominator) * 100.0, 2))
    for c in summary.ab_comparisons:
        for a in c.arms:
            nums.update([float(a.spend_usd), float(a.impressions), float(a.clicks)])
            if a.qualifying_outcomes is not None:
                nums.add(float(a.qualifying_outcomes))
            if a.cost_per_outcome is not None:
                nums.add(float(a.cost_per_outcome))
            if a.secondary_rate_pct is not None:
                nums.add(float(a.secondary_rate_pct))
    for v in summary.video_segments:
        nums.update([float(v.playbacks_at_start), float(v.playbacks_at_end), float(v.cta_clicks)])
        if v.cta_clicks_per_100_starts is not None:
            nums.add(float(v.cta_clicks_per_100_starts))
        if v.completion_rate_pct is not None:
            nums.add(float(v.completion_rate_pct))
    if summary.test_feasibility.estimated_cost_usd is not None:
        nums.add(float(summary.test_feasibility.estimated_cost_usd))
    nums.add(float(summary.test_feasibility.available_for_test_usd))
    return nums


def validate_synthesis(
    bundle: CaseBundle,
    summary: CreativeEvidenceSummary,
    synthesis: LLMCaseInterpretation | SynthesisResponse,
    media_inspected_ads: set[str] | None = None,
) -> ValidatedSynthesis:
    """Deterministically validate creative recommendations, comparisons, evidence_refs, and claim strength."""
    inspected = media_inspected_ads or set()
    auth_ids = _authorized_source_ids(bundle)
    ad_ids = {a.ad_id for a in bundle.ads}
    comp_map = {c.comparison_id: c for c in summary.ab_comparisons}
    indep_comps = _independently_classify_comparisons(bundle)
    valid_timestamps = {v.timestamp_range for v in summary.video_segments}

    findings: list[ClaimValidationFinding] = []
    valid_crs: list[dict] = []
    valid_cmps: list[dict] = []
    valid_refs: list[dict] = []
    valid_media_obs: list[dict] = []
    rejected_count = 0
    ad_media_ext = {a.ad_id: a.media_path.lower() for a in bundle.ads}

    # 0. Independently verify summary.ab_comparisons against CaseBundle
    for ab_sum in summary.ab_comparisons:
        exp_cls, exp_p = indep_comps.get(ab_sum.comparison_id, ("inconclusive_or_unavailable", None))
        if ab_sum.classification != exp_cls or ab_sum.p_value != exp_p:
            rejected_count += 1
            findings.append(
                ClaimValidationFinding(
                    claim_location="creative_evidence_summary",
                    claim_type="statistical",
                    valid=False,
                    reason=f"Tampered/mismatched statistical summary for {ab_sum.comparison_id}: ({ab_sum.classification}, p={ab_sum.p_value}) != ({exp_cls}, p={exp_p})",
                    source_id=ab_sum.comparison_id,
                )
            )

    # 1. Validate evidence_refs
    for ref in synthesis.evidence_refs:
        if ref.source_id not in auth_ids:
            rejected_count += 1
            findings.append(
                ClaimValidationFinding(
                    claim_location="evidence_refs",
                    claim_type="provenance",
                    valid=False,
                    reason=f"Unauthorized or fabricated source_id '{ref.source_id}'",
                    source_id=ref.source_id,
                )
            )
        else:
            valid_refs.append({"source_id": ref.source_id, "detail": ref.detail})
            findings.append(
                ClaimValidationFinding(
                    claim_location="evidence_refs",
                    claim_type="provenance",
                    valid=True,
                    reason="Authorized source_id",
                    source_id=ref.source_id,
                )
            )

    # 2. Validate creative_recommendations
    for cr in synthesis.creative_recommendations:
        err: str | None = None
        if cr.ad_variant_id is not None and cr.ad_variant_id not in ad_ids:
            err = f"Unauthorized ad_variant_id '{cr.ad_variant_id}'"
        elif cr.source_id is not None and cr.source_id not in auth_ids:
            err = f"Unauthorized source_id '{cr.source_id}'"
        elif cr.reference is not None and re.match(r"^\d{2}:\d{2}[–-]\d{2}:\d{2}$", cr.reference.strip()):
            norm_ts = cr.reference.strip().replace("-", "–")
            if norm_ts not in valid_timestamps and (cr.ad_variant_id not in inspected):
                err = f"Timestamp '{cr.reference}' not supported by video_segment_metrics or inspected media"
        elif _VISUAL_AUDIO_WORDS.search(f"{cr.proposed_change} {cr.reason} {cr.reference or ''}"):
            if cr.ad_variant_id not in inspected:
                auth_text = " ".join(
                    [a.ad_copy or "" for a in bundle.ads] + [ab.changed_element for ab in bundle.ab_tests]
                ).lower()
                if not cr.reference or cr.reference.lower() not in auth_text:
                    err = f"Visual/audio claim for '{cr.ad_variant_id}' without media inspection"
            elif _AUDIO_ONLY_WORDS.search(f"{cr.proposed_change} {cr.reason} {cr.reference or ''}") and not ad_media_ext.get(cr.ad_variant_id or "", "").endswith(".mp4"):
                err = f"Audio claim for image-only asset '{cr.ad_variant_id}'"

        if err:
            rejected_count += 1
            findings.append(
                ClaimValidationFinding(
                    claim_location="creative_recommendations",
                    claim_type="visual_audio" if "Visual" in err or "Timestamp" in err else "provenance",
                    valid=False,
                    reason=err,
                    entity_ref=cr.ad_variant_id,
                    source_id=cr.source_id,
                )
            )
        else:
            item = {
                "ad_variant_id": cr.ad_variant_id,
                "element": cr.element,
                "proposed_change": cr.proposed_change,
            }
            if cr.reference is not None:
                item["reference"] = cr.reference
            if cr.reason:
                item["reason"] = cr.reason
            if cr.source_id is not None:
                item["source_id"] = cr.source_id
            if cr.ad_variant_id in inspected and _VISUAL_AUDIO_WORDS.search(f"{cr.proposed_change} {cr.reason} {cr.reference or ''}"):
                item["observation_status"] = "UNVERIFIED_MODEL_OBSERVATION"
            valid_crs.append(item)
            findings.append(
                ClaimValidationFinding(
                    claim_location="creative_recommendations",
                    claim_type="hypothetical",
                    valid=True,
                    reason="Valid creative recommendation",
                    entity_ref=cr.ad_variant_id,
                    source_id=cr.source_id,
                )
            )

    # 3. Validate comparisons
    for cmp in synthesis.comparisons:
        err = None
        if cmp.status == "analyzed":
            if not cmp.comparison_id or cmp.comparison_id not in comp_map:
                err = f"Unauthorized or missing comparison_id '{cmp.comparison_id}'"
            else:
                ab_sum = comp_map[cmp.comparison_id]
                expected_arms = {a.arm_id for a in ab_sum.arms}
                if set(cmp.arms) != expected_arms:
                    err = f"Arm mismatch for {cmp.comparison_id}: {cmp.arms} != {sorted(expected_arms)}"
                elif cmp.finding:
                    indep_cls, _ = indep_comps.get(cmp.comparison_id, ("inconclusive_or_unavailable", None))
                    auth_nums = _authorized_numbers_for_case(bundle, summary)
                    cited_nums = [float(x) for x in re.findall(r"\$(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)%", cmp.finding) for x in x if x]
                    bad_nums = [n for n in cited_nums if all(abs(n - an) > 0.05 for an in auth_nums)]
                    if _CAUSAL_WORDS.search(cmp.finding) and indep_cls != "causal_supported":
                        err = f"Causal claim in {cmp.comparison_id} not supported (classification={indep_cls})"
                    elif _STAT_WORDS.search(cmp.finding) and indep_cls not in ("causal_supported", "statistical_association"):
                        err = f"Statistical significance claim in {cmp.comparison_id} not supported (classification={indep_cls})"
                    elif bad_nums:
                        err = f"Numeric claim(s) {bad_nums} in {cmp.comparison_id} inconsistent with authorized evidence"
        elif cmp.status == "proposed":
            if cmp.comparison_id is not None:
                err = "Proposed comparison must have comparison_id=null"
            elif not cmp.decision_rule:
                err = "Proposed comparison must include decision_rule"

        if err:
            rejected_count += 1
            findings.append(
                ClaimValidationFinding(
                    claim_location="comparisons",
                    claim_type="causal" if "Causal" in err else "statistical" if "Statistical" in err else "provenance",
                    valid=False,
                    reason=err,
                    source_id=cmp.comparison_id,
                )
            )
        else:
            out_cmp: dict = {
                "status": cmp.status,
                "comparison_id": cmp.comparison_id,
                "arms": cmp.arms,
                "varied": cmp.varied,
                "held_fixed": cmp.held_fixed,
            }
            if cmp.status == "analyzed":
                out_cmp["finding"] = cmp.finding or ""
            else:
                out_cmp["decision_rule"] = cmp.decision_rule or ""
                # Authoritatively attach Python-computed test feasibility when fees are verified
                tf = summary.test_feasibility
                if tf.fees_verified and tf.estimated_cost_usd is not None:
                    out_cmp["estimated_cost_usd"] = int(tf.estimated_cost_usd) if float(tf.estimated_cost_usd).is_integer() else tf.estimated_cost_usd
                    out_cmp["available_for_test_usd"] = int(tf.available_for_test_usd) if float(tf.available_for_test_usd).is_integer() else tf.available_for_test_usd
                    out_cmp["fits_budget"] = tf.fits_budget
                if tf.fits_deadline is not None:
                    out_cmp["fits_deadline"] = tf.fits_deadline
            valid_cmps.append(out_cmp)
            findings.append(
                ClaimValidationFinding(
                    claim_location="comparisons",
                    claim_type="hypothetical" if cmp.status == "proposed" else "descriptive",
                    valid=True,
                    reason="Valid comparison",
                    source_id=cmp.comparison_id,
                )
            )

    # 3b. Validate media_observations (if SynthesisResponse)
    if isinstance(synthesis, SynthesisResponse):
        for obs in synthesis.media_observations:
            m_err: str | None = None
            if obs.ad_id not in ad_ids:
                m_err = f"Unauthorized or fabricated ad_id '{obs.ad_id}' in media_observations"
            elif obs.ad_id not in inspected:
                m_err = f"Media observation for uninspected or unloaded ad '{obs.ad_id}'"
            elif _AUDIO_ONLY_WORDS.search(f"{obs.observed_details} {obs.interpretation}") and not ad_media_ext.get(obs.ad_id, "").endswith(".mp4"):
                m_err = f"Unsupported audio claim on image-only asset '{obs.ad_id}'"

            if m_err:
                rejected_count += 1
                findings.append(
                    ClaimValidationFinding(
                        claim_location="media_observations",
                        claim_type="visual_audio",
                        valid=False,
                        reason=m_err,
                        entity_ref=obs.ad_id,
                    )
                )
            else:
                valid_media_obs.append(
                    {
                        "ad_id": obs.ad_id,
                        "observed_details": obs.observed_details,
                        "interpretation": obs.interpretation,
                        "asset_loaded": True,
                        "verification_status": "UNVERIFIED_MODEL_OBSERVATION",
                    }
                )
                findings.append(
                    ClaimValidationFinding(
                        claim_location="media_observations",
                        claim_type="visual_audio",
                        valid=True,
                        reason="Loaded asset observation preserved as UNVERIFIED_MODEL_OBSERVATION",
                        entity_ref=obs.ad_id,
                    )
                )

    # 4. Check rationale for unsupported causal/statistical claims if any comparison failed causality
    rationale = synthesis.rationale
    if rationale:
        has_causal_support = any(cls == "causal_supported" for cls, _ in indep_comps.values())
        has_stat_support = any(cls in ("causal_supported", "statistical_association") for cls, _ in indep_comps.values())
        if _CAUSAL_WORDS.search(rationale) and not has_causal_support:
            rejected_count += 1
            findings.append(
                ClaimValidationFinding(
                    claim_location="rationale",
                    claim_type="causal",
                    valid=False,
                    reason="Causal claim in rationale without causal_supported experiment",
                )
            )
        elif _STAT_WORDS.search(rationale) and not has_stat_support:
            rejected_count += 1
            findings.append(
                ClaimValidationFinding(
                    claim_location="rationale",
                    claim_type="statistical",
                    valid=False,
                    reason="Statistical significance claim in rationale without statistically supported experiment",
                )
            )

    creative_conf: Literal["HIGH", "MEDIUM", "LOW"]
    if rejected_count > 0:
        creative_conf = "LOW"
    elif valid_crs or valid_cmps:
        creative_conf = "HIGH"
    else:
        creative_conf = "MEDIUM"

    return ValidatedSynthesis(
        creative_recommendations=valid_crs,
        comparisons=valid_cmps,
        evidence_refs=valid_refs,
        rationale=rationale,
        creative_confidence=creative_conf,
        synthesis_status="ok",
        media_inspected_ads=sorted(inspected),
        media_observations=valid_media_obs,
        findings=findings,
        rejected_count=rejected_count,
    )
