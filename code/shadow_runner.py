from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from llm_adapter import LLMAdapter, LLMUsageRecord, UsageTracker
from loader import DatasetLoader
from models import CaseBundle
from nl_schema import ValidatedNLParams
from nl_validator import validate_nl_extractions


DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "evaluation" / "shadow_artifacts"
DEFAULT_REPORT_PATH = Path(__file__).resolve().parent / "evaluation" / "shadow_report.md"


def derive_expected_financials_from_sources(bundle: CaseBundle) -> dict:
    """Independently derive expected NL financial parameters from authorized source records (not mock outputs)."""
    req = bundle.request
    expected_contribs: dict[str, float] = {}
    expected_res_prices: dict[str, float] = {}

    for m in re.finditer(r"\$(\d+(?:\.\d+)?)\s+(?:per qualifying unit\s+)?for\s+(ad_\d+)", req.question):
        expected_contribs[m.group(2)] = float(m.group(1))

    for (_, ad_id), lim in bundle.ad_limits.items():
        m_res = re.search(
            r"full \$(\d+(?:\.\d+)?)\s+booking\.\s*Contribution is \$(\d+(?:\.\d+)?)\s+per qualifying order",
            lim.reason,
        )
        if m_res:
            expected_res_prices[ad_id] = float(m_res.group(1))
            expected_contribs[ad_id] = float(m_res.group(2))

    return {
        "per_ad_contributions": expected_contribs,
        "reservation_mode": bool(expected_res_prices),
        "reservation_prices": expected_res_prices,
    }


def select_shadow_cases(loader: DatasetLoader) -> list[CaseBundle]:
    """Select the 16 net_value cases with missing CSV outcome_value_usd (includes the 10 reservation cases)."""
    reqs = loader.load_all_requests("marketing_requests.csv")
    selected = [r for r in reqs if r.objective == "net_value" and r.outcome_value_usd is None]
    return [loader.load_case_bundle(r.case_id, "marketing_requests.csv") for r in selected]


def run_shadow_evaluation(
    adapter: LLMAdapter,
    loader: DatasetLoader | None = None,
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
    report_path: Path | str = DEFAULT_REPORT_PATH,
    max_budget_usd: float = 2.0,
) -> dict:
    """Execute controlled shadow-mode extraction & validation without touching allocator or output.csv."""
    ds_loader = loader or DatasetLoader()
    bundles = select_shadow_cases(ds_loader)
    art_dir = Path(artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    tracker = UsageTracker()
    case_results: list[dict] = []

    total_extracted = 0
    total_verified = 0
    total_ambiguous = 0
    total_rejected = 0
    exact_ground_truth_matches = 0

    for bundle in bundles:
        cid = bundle.request.case_id
        expected = derive_expected_financials_from_sources(bundle)

        # Cost guard before making a live API call
        cum_cost = tracker.total_cost_usd or 0.0
        cfg = getattr(adapter, "config", None)
        if cfg is not None:
            from llm_adapter import estimate_gemini_cost
            est_next = estimate_gemini_cost(cfg.model, 2000, cfg.max_output_tokens)
            if est_next is None:
                raise RuntimeError(f"Pricing unavailable for model '{cfg.model}'; stopping per cost control.")
            if cum_cost + est_next > max_budget_usd:
                break

        try:
            if hasattr(adapter, "interpret_case_financial"):
                raw_fin, usage = adapter.interpret_case_financial(bundle)
                nl_ext = raw_fin.to_nl_extraction()
                raw_dump = raw_fin.model_dump()
            else:
                raw_interp, usage = adapter.interpret_case(bundle)
                nl_ext = raw_interp.nl_extractions
                raw_dump = raw_interp.model_dump()
            tracker.add(usage)
            validated: ValidatedNLParams = validate_nl_extractions(bundle, nl_ext)

            # Count extraction statuses
            fin_items = (
                list(validated.validated_extraction.per_ad_contributions)
                + list(validated.validated_extraction.reservation_options)
            )
            total_extracted += len(fin_items)
            total_verified += sum(1 for i in fin_items if i.validation_status == "VERIFIED")
            total_ambiguous += sum(1 for i in fin_items if i.confidence == "AMBIGUOUS")
            total_rejected += sum(1 for i in fin_items if i.validation_status == "REJECTED")

            gt_match = (
                validated.per_ad_contributions == expected["per_ad_contributions"]
                and validated.reservation_mode == expected["reservation_mode"]
                and validated.reservation_prices == expected["reservation_prices"]
            )
            if gt_match:
                exact_ground_truth_matches += 1

            artifact = {
                "case_id": cid,
                "api_status": "ok",
                "raw_interpretation": raw_dump,
                "validated_params": validated.model_dump(),
                "expected_ground_truth": expected,
                "ground_truth_match": gt_match,
            }
            (art_dir / f"{cid}.json").write_text(
                json.dumps(artifact, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            case_results.append(
                {
                    "case_id": cid,
                    "api_status": "ok",
                    "ground_truth_match": gt_match,
                    "verified_contribs": validated.per_ad_contributions,
                    "rejected_count": len(validated.rejected_items),
                }
            )
        except Exception as exc:
            err_rec = LLMUsageRecord(
                provider=getattr(adapter, "provider", "gemini"),
                model=getattr(getattr(adapter, "config", None), "model", "unknown"),
                case_id=cid,
                timestamp=datetime.now(timezone.utc).isoformat(),
                calls=1,
                api_status="error",
                error_message=str(exc),
                estimated_cost_usd=None,
            )
            tracker.add(err_rec)
            artifact = {
                "case_id": cid,
                "api_status": "error",
                "error": str(exc),
                "expected_ground_truth": expected,
                "ground_truth_match": False,
            }
            (art_dir / f"{cid}.json").write_text(
                json.dumps(artifact, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            case_results.append(
                {
                    "case_id": cid,
                    "api_status": "error",
                    "ground_truth_match": False,
                    "error": str(exc),
                }
            )

    ver_rate = round((total_verified / total_extracted) * 100.0, 2) if total_extracted else 0.0
    amb_rate = round((total_ambiguous / total_extracted) * 100.0, 2) if total_extracted else 0.0
    rej_rate = round((total_rejected / total_extracted) * 100.0, 2) if total_extracted else 0.0

    max_latency = max((r.latency_ms for r in tracker.records), default=0.0)
    total_retries = sum(r.retry_count for r in tracker.records)

    summary = {
        "total_cases": len(bundles),
        "exact_ground_truth_matches": exact_ground_truth_matches,
        "total_api_calls": tracker.total_calls,
        "successful_calls": tracker.successful_calls,
        "failed_calls": tracker.failed_calls,
        "total_retries": total_retries,
        "total_input_tokens": tracker.total_input_tokens,
        "total_output_tokens": tracker.total_output_tokens,
        "total_tokens": tracker.total_tokens,
        "estimated_cost_usd": tracker.total_cost_usd,
        "average_latency_ms": tracker.average_latency_ms,
        "max_latency_ms": round(max_latency, 2),
        "verification_rate_pct": ver_rate,
        "ambiguity_rate_pct": amb_rate,
        "rejection_rate_pct": rej_rate,
        "cases": case_results,
    }

    rep = Path(report_path)
    rep.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Shadow Mode Extraction & Usage Report",
        "",
        f"- **Total Unique Shadow Cases**: {summary['total_cases']} (16 NL `net_value` cases, including 10 reservation subset)",
        f"- **Exact Ground-Truth Matches**: {exact_ground_truth_matches} / {summary['total_cases']}",
        f"- **Total API Calls**: {summary['total_api_calls']} (ok: {summary['successful_calls']}, failed: {summary['failed_calls']})",
        f"- **Tokens**: input={summary['total_input_tokens']}, output={summary['total_output_tokens']}, total={summary['total_tokens']}",
        f"- **Estimated Cost (USD)**: {summary['estimated_cost_usd'] if summary['estimated_cost_usd'] is not None else 'unavailable'}",
        f"- **Average Latency (ms)**: {summary['average_latency_ms']}",
        f"- **Extraction Rates**: verified={ver_rate}%, ambiguous={amb_rate}%, rejected={rej_rate}%",
        "",
        "## Per-Case Results",
        "",
        "| case_id | api_status | ground_truth_match | rejected_count |",
        "| --- | --- | --- | --- |",
    ]
    for cr in case_results:
        lines.append(
            f"| {cr['case_id']} | {cr['api_status']} | {cr['ground_truth_match']} | {cr.get('rejected_count', '-')} |"
        )
    rep.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
