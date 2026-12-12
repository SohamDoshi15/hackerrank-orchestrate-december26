from __future__ import annotations

from creative_validator import validate_synthesis
from llm_adapter import LLMUsageRecord, UsageTracker
from models import CaseBundle, CreativeEvidenceSummary, ValidatedSynthesis
from media_inspector import select_authorized_media_assets


def synthesize_case_creative(
    bundle: CaseBundle,
    candidates: list,
    allocations: list,
    unallocated_budget_usd: float,
    creative_summary: CreativeEvidenceSummary,
    adapter,
    tracker: UsageTracker | None = None,
) -> ValidatedSynthesis:
    """Run Stage 5B creative synthesis with on-demand authorized media and safe failure handling."""
    media_assets = select_authorized_media_assets(bundle)
    inspected_ads = {a.ad_id for a in media_assets}

    try:
        raw_syn, usage = adapter.interpret_case_synthesis(
            bundle,
            candidates,
            allocations,
            unallocated_budget_usd,
            creative_summary,
            media_assets=media_assets,
        )
        if tracker is not None:
            tracker.add(usage)
        return validate_synthesis(bundle, creative_summary, raw_syn, media_inspected_ads=inspected_ads)
    except Exception as exc:
        if tracker is not None:
            tracker.add(
                LLMUsageRecord(
                    provider=getattr(adapter, "provider", "gemini"),
                    model=getattr(getattr(adapter, "config", None), "model", "unknown"),
                    case_id=bundle.request.case_id,
                    calls=1,
                    api_status="error",
                    error_message=str(exc),
                    estimated_cost_usd=None,
                )
            )
        return ValidatedSynthesis(
            creative_recommendations=[],
            comparisons=[],
            evidence_refs=[],
            rationale="",
            creative_confidence="LOW",
            synthesis_status="failed",
            error_message=str(exc),
            media_inspected_ads=sorted(inspected_ads),
            findings=[],
            rejected_count=0,
        )
