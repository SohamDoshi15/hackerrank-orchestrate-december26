from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from pydantic import SecretStr

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from evaluation.main import evaluate_output_csv
from gemini_adapter import GeminiAdapter, GeminiConfig
from llm_adapter import MockLLMAdapter, UsageTracker
from loader import DEFAULT_DATASET_DIR, DatasetLoader
from pipeline import OUTPUT_COLUMNS, estimate_run_preflight, run_pipeline, run_single_case

LOADER = DatasetLoader()


def test_full_pipeline_37_samples_and_independent_evaluator(tmp_path: Path) -> None:
    out_csv = tmp_path / "sample_out.csv"
    ckpt = tmp_path / "ckpt.jsonl"
    eval_dir = tmp_path / "eval"

    res = run_pipeline(
        adapter=MockLLMAdapter(),
        requests_csv="sample_marketing_requests.csv",
        output_csv_path=out_csv,
        checkpoint_path=ckpt,
        loader=LOADER,
    )
    assert res["completed"] is True
    assert res["processed_cases"] == 37

    # Check exact 8-column header and 37 unique rows
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == OUTPUT_COLUMNS
        rows = list(reader)
    assert len(rows) == 37

    # Compare financial allocations & decision metrics against dataset/sample_output.csv
    with (DEFAULT_DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8", newline="") as f:
        exp_map = {r["case_id"]: r for r in csv.DictReader(f)}

    for row in rows:
        cid = row["case_id"]
        exp_a = sorted([(a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in json.loads(exp_map[cid]["allocations_json"])])
        act_a = sorted([(a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in json.loads(row["allocations_json"])])
        assert act_a == exp_a
        assert float(row["unallocated_budget_usd"]) == float(exp_map[cid]["unallocated_budget_usd"])

    eval_summary = evaluate_output_csv(out_csv, requests_csv="sample_marketing_requests.csv", eval_dir=eval_dir, loader=LOADER)
    assert eval_summary["passed"] is True
    assert eval_summary["total_cases"] == 37
    assert eval_summary["error_count"] == 0
    assert (eval_dir / "evaluation.md").exists()
    assert (eval_dir / "case_results.csv").exists()
    assert (eval_dir / "verification_errors.csv").exists()
    assert (eval_dir / "run_summary.json").exists()


def test_checkpoint_resume_no_duplicate_calls(tmp_path: Path) -> None:
    out_csv = tmp_path / "sample_out.csv"
    ckpt = tmp_path / "ckpt.jsonl"
    run1 = run_pipeline(adapter=MockLLMAdapter(), requests_csv="sample_marketing_requests.csv", output_csv_path=out_csv, checkpoint_path=ckpt, loader=LOADER)
    assert run1["cache_hits"] == 0
    assert run1["tracker"].total_calls == 37

    # Resume from checkpoint -> 37 cache hits, 0 new API calls
    run2 = run_pipeline(adapter=MockLLMAdapter(), requests_csv="sample_marketing_requests.csv", output_csv_path=out_csv, checkpoint_path=ckpt, loader=LOADER)
    assert run2["cache_hits"] == 37
    assert run2["tracker"].total_calls == 0


def test_budget_exhaustion_stops_safely_before_call(tmp_path: Path) -> None:
    cfg = GeminiConfig(api_key=SecretStr("test-key"), model="gemini-3.5-flash-lite", max_output_tokens=2048)
    valid_json = '{"creative_recommendations":[],"comparisons":[],"evidence_refs":[],"media_observations":[],"rationale":"ok"}'
    fake_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **_: SimpleNamespace(
                text=valid_json,
                usage_metadata=SimpleNamespace(prompt_token_count=1000, candidates_token_count=500, total_token_count=1500),
            )
        )
    )
    adapter = GeminiAdapter(config=cfg, client=fake_client, sleep_fn=lambda _: None)
    out_csv = tmp_path / "out.csv"
    res = run_pipeline(
        adapter=adapter,
        requests_csv="sample_marketing_requests.csv",
        output_csv_path=out_csv,
        max_budget_usd=0.001,  # Too small even for 1 call
        loader=LOADER,
    )
    assert res["completed"] is False
    assert res["stopped_early"] is True
    assert not out_csv.exists()  # Never write partial output.csv


def test_creative_and_financial_failures_handled_safely() -> None:
    class _FailAllClient:
        def __init__(self) -> None:
            self.models = SimpleNamespace(generate_content=lambda **_: (_ for _ in ()).throw(RuntimeError("503 unavailable")))

    cfg = GeminiConfig(api_key=SecretStr("test-key"), model="gemini-3.5-flash-lite", max_retries=0)
    adapter = GeminiAdapter(config=cfg, client=_FailAllClient(), sleep_fn=lambda _: None)

    # 1. Deterministic case (case_01): creative fails, financial decision preserved!
    b01 = LOADER.load_case_bundle("case_01", "sample_marketing_requests.csv")
    tracker = UsageTracker()
    res01 = run_single_case(b01, adapter, tracker, max_budget_usd=3.0)
    assert res01["meta"]["synthesis_status"] == "failed"
    assert res01["meta"]["allocated_usd"] == 165
    assert res01["meta"]["unallocated_usd"] == 15
    assert res01["row"]["creative_recommendations_json"] == "[]"

    # 2. NL net_value case (case_36): financial extraction fails -> abstains safely ($0 allocated)
    b36 = LOADER.load_case_bundle("case_36", "marketing_requests.csv")
    res36 = run_single_case(b36, adapter, tracker, max_budget_usd=3.0)
    assert res36["meta"]["allocated_usd"] == 0
    assert res36["meta"]["unallocated_usd"] == 125
    assert res36["row"]["allocations_json"] == "[]"


def test_evaluator_catches_tampered_csv_rows(tmp_path: Path) -> None:
    out_csv = tmp_path / "sample_out.csv"
    run_pipeline(adapter=MockLLMAdapter(), requests_csv="sample_marketing_requests.csv", output_csv_path=out_csv, loader=LOADER)

    # Corrupt row 0: bad unallocated_budget_usd, malformed JSON, and duplicate case_id
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    rows[0]["unallocated_budget_usd"] = "9999"
    rows[1]["allocations_json"] = "{bad json"
    rows[2]["case_id"] = rows[0]["case_id"]  # duplicate + missing original case_id

    tampered = tmp_path / "tampered.csv"
    with tampered.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    ev = evaluate_output_csv(tampered, requests_csv="sample_marketing_requests.csv", eval_dir=tmp_path / "ev_bad", loader=LOADER)
    assert ev["passed"] is False
    assert ev["error_count"] >= 4


def test_preflight_estimate_under_3_usd() -> None:
    pf = estimate_run_preflight(LOADER, "marketing_requests.csv", model="gemini-3.5-flash-lite", max_budget_usd=3.0)
    assert pf["total_cases"] == 500
    assert pf["financial_calls"] == 16
    assert pf["synthesis_calls"] == 500
    assert pf["passes_cap"] is True
