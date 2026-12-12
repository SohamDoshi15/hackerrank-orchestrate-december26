from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from evaluation.main import evaluate_output_csv
from gemini_adapter import GeminiAdapter, GeminiConfig
from llm_adapter import MockLLMAdapter
from loader import DatasetLoader
from pipeline import DEFAULT_MAX_BUDGET_USD, estimate_run_preflight, run_pipeline


def write_usage_report(
    usage_report_path: Path,
    run_info: dict,
    preflight: dict,
    max_budget_usd: float,
) -> None:
    tracker = run_info["tracker"]
    records = tracker.records
    fin_calls = sum(1 for r in records if r.calls and r.case_id and r.estimated_cost_usd is not None and r.input_tokens > 0)
    # Approximate stage split by record order or model; exact totals from tracker
    latencies = [r.latency_ms for r in records if r.api_status == "ok"]
    avg_lat = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    max_lat = round(max(latencies), 2) if latencies else 0.0
    retries = sum(r.retry_count for r in records)
    total_reqs = run_info["total_cases"]
    avg_tok = round(tracker.total_tokens / total_reqs, 2) if total_reqs else 0.0
    tot_cost = tracker.total_cost_usd
    avg_cost = round(tot_cost / total_reqs, 6) if (tot_cost is not None and total_reqs) else None
    models = sorted({f"{r.provider}/{r.model}" for r in records}) or ["none"]

    lines = [
        "# Token Usage and Cost Report",
        "",
        f"- **Models Used**: {', '.join(models)}",
        f"- **Total Requests in Run**: {total_reqs}",
        f"- **Total Model Calls**: {tracker.total_calls} (ok: {tracker.successful_calls}, failed: {tracker.failed_calls}, retries: {retries})",
        f"- **Cache Hits**: {run_info['cache_hits']}",
        f"- **Input Tokens**: {tracker.total_input_tokens}",
        f"- **Output Tokens**: {tracker.total_output_tokens}",
        f"- **Total Tokens**: {tracker.total_tokens}",
        f"- **Average Tokens per Request**: {avg_tok}",
        f"- **Estimated Total Cost (USD)**: {tot_cost if tot_cost is not None else 'unavailable'}",
        f"- **Estimated Cost per Request (USD)**: {avg_cost if avg_cost is not None else 'unavailable'}",
        f"- **Average Latency (ms)**: {avg_lat}",
        f"- **Max Latency (ms)**: {max_lat}",
        f"- **Preflight Upper-Bound Estimate (USD)**: {preflight.get('conservative_upper_bound_usd')}",
        f"- **Hard Budget Cap (USD)**: ${max_budget_usd:.2f} (Respected: {tot_cost is None or tot_cost <= max_budget_usd})",
    ]
    usage_report_path.parent.mkdir(parents=True, exist_ok=True)
    usage_report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run marketing budget allocation agent.")
    parser.add_argument("--requests", default="marketing_requests.csv")
    parser.add_argument("--output", default=str(CODE_DIR.parent / "output.csv"))
    parser.add_argument("--checkpoint", default=str(CODE_DIR / "evaluation" / "checkpoint.jsonl"))
    parser.add_argument("--max-budget", type=float, default=DEFAULT_MAX_BUDGET_USD)
    parser.add_argument("--mock", action="store_true", help="Use offline MockLLMAdapter")
    parser.add_argument("--preflight-only", action="store_true", help="Only print cost preflight")
    args = parser.parse_args()

    loader = DatasetLoader()
    if args.mock:
        adapter = MockLLMAdapter()
        model_name = "mock-deterministic-v1"
    else:
        cfg = GeminiConfig.from_env()
        adapter = GeminiAdapter(config=cfg)
        model_name = cfg.model

    preflight = estimate_run_preflight(loader, args.requests, model=model_name, max_budget_usd=args.max_budget)
    if args.preflight_only:
        print(json.dumps(preflight, indent=2))
        return 0
    if not args.mock and not preflight.get("passes_cap", False):
        print(f"Preflight failed: {preflight}", file=sys.stderr)
        return 2

    run_info = run_pipeline(
        adapter=adapter,
        requests_csv=args.requests,
        output_csv_path=args.output,
        checkpoint_path=args.checkpoint,
        max_budget_usd=args.max_budget,
        loader=loader,
    )
    write_usage_report(CODE_DIR / "evaluation" / "usage_report.md", run_info, preflight, args.max_budget)

    if not run_info["completed"]:
        print(f"Stopped early: {run_info['stop_reason']}", file=sys.stderr)
        return 3

    eval_res = evaluate_output_csv(
        output_csv_path=args.output,
        requests_csv=args.requests,
        eval_dir=CODE_DIR / "evaluation",
    )
    print(json.dumps({"passed": eval_res["passed"], "total_cases": eval_res["total_cases"], "error_count": eval_res["error_count"]}, indent=2))
    return 0 if eval_res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
