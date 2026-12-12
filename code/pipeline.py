from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from allocator import allocate_budget
from creative_engine import build_creative_evidence
from creative_synthesis import synthesize_case_creative
from llm_adapter import LLMAdapter, LLMUsageRecord, UsageTracker, estimate_gemini_cost
from loader import DEFAULT_DATASET_DIR, DatasetLoader
from metrics import compute_case_candidates
from models import AllocationItem, CandidateMetrics, CaseBundle, ValidatedSynthesis
from nl_schema import NLInstructionExtraction, ValidatedNLParams
from nl_validator import validate_nl_extractions
from prompt_builder import build_financial_prompt, build_synthesis_prompt
from verifier import verify_case_decision


OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

PIPELINE_VERSION = "stage6-v1"
DEFAULT_MAX_BUDGET_USD = 3.00


class BudgetCapExceededError(RuntimeError):
    """Raised before making an API call that would exceed the hard USD cap."""


def _clean_num(val: float) -> int | float:
    return int(val) if float(val).is_integer() else round(float(val), 2)


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _bundle_fingerprint(bundle: CaseBundle) -> str:
    raw = f"{PIPELINE_VERSION}|{bundle.request.case_id}|{bundle.request.as_of}|{bundle.request.budget_usd}|{bundle.request.question}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _serialize_allocations(allocs: list[AllocationItem]) -> str:
    arr = [
        {
            "ad_variant_id": a.ad_variant_id,
            "scope": {"scope_id": a.scope.scope_id},
            "allocation_usd": _clean_num(a.allocation_usd),
        }
        for a in allocs
    ]
    return _compact_json(arr)


def _serialize_decision_metrics(candidates: list[CandidateMetrics]) -> str:
    arr = []
    for c in candidates:
        arr.append(
            {
                "ad_variant_id": c.ad_variant_id,
                "scope": {"scope_id": c.scope_id},
                "spend_usd": c.spend_usd,
                "qualifying_outcomes": c.qualifying_outcomes,
                "primary": c.primary.model_dump(),
                "secondary": c.secondary.model_dump(),
            }
        )
    return _compact_json(arr)


def _check_budget_before_call(
    tracker: UsageTracker,
    adapter: LLMAdapter,
    est_in_tokens: int,
    max_budget_usd: float,
) -> None:
    cfg = getattr(adapter, "config", None)
    if cfg is None:
        return  # Offline mock adapter has $0 cost
    est_cost = estimate_gemini_cost(cfg.model, est_in_tokens, cfg.max_output_tokens)
    if est_cost is None:
        raise BudgetCapExceededError(f"Pricing unavailable for model '{cfg.model}'; halting safely.")
    cum = tracker.total_cost_usd or 0.0
    if cum + est_cost > max_budget_usd:
        raise BudgetCapExceededError(
            f"Cumulative cost ${cum:.4f} + worst-case next call ${est_cost:.4f} exceeds ${max_budget_usd:.2f} cap."
        )


def estimate_run_preflight(
    loader: DatasetLoader,
    requests_csv: str = "marketing_requests.csv",
    model: str = "gemini-3.5-flash-lite",
    max_budget_usd: float = DEFAULT_MAX_BUDGET_USD,
) -> dict[str, Any]:
    """Calculate conservative preflight token and cost estimate before any full-run API calls."""
    reqs = loader.load_all_requests(requests_csv)
    fin_calls = 0
    syn_calls = len(reqs)
    est_fin_in = 0
    est_syn_in = 0

    for r in reqs:
        b = loader.load_case_bundle(r.case_id, requests_csv)
        if r.objective == "net_value" and r.outcome_value_usd is None:
            fin_calls += 1
            sys_f, usr_f = build_financial_prompt(b)
            est_fin_in += (len(sys_f) + len(usr_f)) // 4
        # Approximate synthesis prompt size
        est_syn_in += (len(r.question) + len(b.brief.raw_markdown)) // 4 + 900

    est_fin_out = fin_calls * 1100
    est_syn_out = syn_calls * 550
    fin_cost = estimate_gemini_cost(model, est_fin_in, est_fin_out)
    syn_cost = estimate_gemini_cost(model, est_syn_in, est_syn_out)
    if fin_cost is None or syn_cost is None:
        return {"passes_cap": False, "reason": f"Unknown pricing for model '{model}'"}

    # Include 15% retry & multimodal buffer
    base_cost = fin_cost + syn_cost
    conservative_upper = round(base_cost * 1.15 + 0.25, 4)
    return {
        "model": model,
        "total_cases": len(reqs),
        "financial_calls": fin_calls,
        "synthesis_calls": syn_calls,
        "est_input_tokens": est_fin_in + est_syn_in,
        "est_output_tokens": est_fin_out + est_syn_out,
        "base_estimated_cost_usd": round(base_cost, 4),
        "conservative_upper_bound_usd": conservative_upper,
        "max_budget_usd": max_budget_usd,
        "passes_cap": conservative_upper <= max_budget_usd,
    }


def run_single_case(
    bundle: CaseBundle,
    adapter: LLMAdapter,
    tracker: UsageTracker,
    max_budget_usd: float = DEFAULT_MAX_BUDGET_USD,
) -> dict[str, Any]:
    """Execute the complete 14-step per-case pipeline while preserving financial authority."""
    req = bundle.request
    requires_nl_fin = req.objective == "net_value" and req.outcome_value_usd is None
    fin_status = "not_required"
    validated_nl: ValidatedNLParams | None = None

    if requires_nl_fin:
        try:
            sys_f, usr_f = build_financial_prompt(bundle)
            _check_budget_before_call(tracker, adapter, (len(sys_f) + len(usr_f)) // 4, max_budget_usd)
            if hasattr(adapter, "interpret_case_financial"):
                raw_fin, usage = adapter.interpret_case_financial(bundle)  # type: ignore[attr-defined]
                nl_ext = raw_fin.to_nl_extraction()
            else:
                raw_interp, usage = adapter.interpret_case(bundle)
                nl_ext = raw_interp.nl_extractions
            tracker.add(usage)
            validated_nl = validate_nl_extractions(bundle, nl_ext)
            fin_status = "verified" if validated_nl.per_ad_contributions else "rejected_or_empty"
        except BudgetCapExceededError:
            raise
        except Exception as exc:
            fin_status = f"failed: {exc}"
            tracker.add(
                LLMUsageRecord(
                    provider=getattr(adapter, "provider", "gemini"),
                    model=getattr(getattr(adapter, "config", None), "model", "unknown"),
                    case_id=req.case_id,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    calls=1,
                    api_status="error",
                    error_message=str(exc),
                    estimated_cost_usd=None,
                )
            )
            validated_nl = ValidatedNLParams(
                incentive_rule_verified=False,
                validated_extraction=NLInstructionExtraction(),
            )

    cands = compute_case_candidates(
        bundle,
        per_ad_contributions=validated_nl.per_ad_contributions if validated_nl else None,
        reservation_mode=validated_nl.reservation_mode if validated_nl else False,
        reservation_prices=validated_nl.reservation_prices if validated_nl else None,
        incentive_rule_verified=validated_nl.incentive_rule_verified if validated_nl else True,
    )
    allocs, unalloc = allocate_budget(req, cands)

    fin_errors = verify_case_decision(
        bundle,
        cands,
        allocs,
        unalloc,
        per_ad_contributions=validated_nl.per_ad_contributions if validated_nl else None,
        reservation_mode=validated_nl.reservation_mode if validated_nl else False,
        reservation_prices=validated_nl.reservation_prices if validated_nl else None,
        incentive_rule_verified=validated_nl.incentive_rule_verified if validated_nl else True,
        validated_params=validated_nl,
    )
    if fin_errors:
        raise RuntimeError(f"Authoritative financial verification failed for {req.case_id}: {fin_errors}")

    creative_summary = build_creative_evidence(bundle, unalloc, validated_nl=validated_nl)

    # Creative synthesis with budget guard; failure never alters financial decision
    sys_s, usr_s = build_synthesis_prompt(bundle, cands, allocs, unalloc, creative_summary)
    _check_budget_before_call(tracker, adapter, (len(sys_s) + len(usr_s)) // 4, max_budget_usd)
    syn: ValidatedSynthesis = synthesize_case_creative(
        bundle, cands, allocs, unalloc, creative_summary, adapter, tracker=tracker
    )

    rationale_rejected = any(not f.valid and f.claim_location == "rationale" for f in syn.findings)
    rationale = "" if rationale_rejected else syn.rationale.strip()
    if not rationale:
        if not allocs:
            rationale = f"Budget of ${int(req.budget_usd) if float(req.budget_usd).is_integer() else req.budget_usd} left unallocated based on verified evidence at {req.as_of}."
        else:
            rationale = f"Allocated ${_clean_num(req.budget_usd - unalloc)} based on verified campaign performance at {req.as_of}."

    row = {
        "case_id": req.case_id,
        "allocations_json": _serialize_allocations(allocs),
        "unallocated_budget_usd": _clean_num(unalloc),
        "decision_metrics_json": _serialize_decision_metrics(cands),
        "creative_recommendations_json": _compact_json(syn.creative_recommendations if syn.synthesis_status == "ok" else []),
        "comparisons_json": _compact_json(syn.comparisons if syn.synthesis_status == "ok" else []),
        "evidence_refs_json": _compact_json(syn.evidence_refs if syn.synthesis_status == "ok" else []),
        "rationale": rationale,
    }
    meta = {
        "case_id": req.case_id,
        "fingerprint": _bundle_fingerprint(bundle),
        "financial_nl_status": fin_status,
        "synthesis_status": syn.synthesis_status,
        "creative_confidence": syn.creative_confidence,
        "creative_rejected_count": syn.rejected_count,
        "media_inspected_ads": syn.media_inspected_ads,
        "allocated_usd": _clean_num(sum(a.allocation_usd for a in allocs)),
        "unallocated_usd": _clean_num(unalloc),
        "abstained": len(allocs) == 0,
    }
    return {"row": row, "meta": meta}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def _load_checkpoint(checkpoint_path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not checkpoint_path.exists():
        return cache
    for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        fp = rec.get("meta", {}).get("fingerprint")
        cid = rec.get("row", {}).get("case_id")
        if cid and fp:
            cache[cid] = rec
    return cache


def _save_checkpoint_atomic(checkpoint_path: Path, records_by_id: dict[str, dict[str, Any]]) -> None:
    lines = [_compact_json(rec) for rec in records_by_id.values()]
    _atomic_write_text(checkpoint_path, "\n".join(lines) + ("\n" if lines else ""))


def run_pipeline(
    adapter: LLMAdapter,
    requests_csv: str = "marketing_requests.csv",
    output_csv_path: Path | str = Path(__file__).resolve().parent.parent / "output.csv",
    checkpoint_path: Path | str | None = None,
    max_budget_usd: float = DEFAULT_MAX_BUDGET_USD,
    loader: DatasetLoader | None = None,
) -> dict[str, Any]:
    """Run the full pipeline with atomic checkpointing and hard budget cap."""
    ds_loader = loader or DatasetLoader()
    reqs = ds_loader.load_all_requests(requests_csv)
    tracker = UsageTracker()

    ckpt_file = Path(checkpoint_path) if checkpoint_path else None
    completed = _load_checkpoint(ckpt_file) if ckpt_file else {}
    cache_hits = 0
    stopped_early = False
    stop_reason: str | None = None

    ordered_results: list[dict[str, Any]] = []
    for r in reqs:
        bundle = ds_loader.load_case_bundle(r.case_id, requests_csv)
        fp = _bundle_fingerprint(bundle)
        if r.case_id in completed and completed[r.case_id].get("meta", {}).get("fingerprint") == fp:
            cache_hits += 1
            ordered_results.append(completed[r.case_id])
            continue

        try:
            res = run_single_case(bundle, adapter, tracker, max_budget_usd=max_budget_usd)
            completed[r.case_id] = res
            ordered_results.append(res)
            if ckpt_file is not None:
                _save_checkpoint_atomic(ckpt_file, completed)
        except BudgetCapExceededError as exc:
            stopped_early = True
            stop_reason = str(exc)
            break

    if stopped_early:
        return {
            "completed": False,
            "stopped_early": True,
            "stop_reason": stop_reason,
            "processed_cases": len(ordered_results),
            "total_cases": len(reqs),
            "cache_hits": cache_hits,
            "tracker": tracker,
            "results": ordered_results,
        }

    # Serialize complete output.csv atomically with UTF-8 and LF line endings
    out_path = Path(output_csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), prefix=".tmp_out_", suffix=".csv")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
            writer.writeheader()
            for item in ordered_results:
                writer.writerow(item["row"])
        os.replace(tmp_name, out_path)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)

    return {
        "completed": True,
        "stopped_early": False,
        "stop_reason": None,
        "processed_cases": len(ordered_results),
        "total_cases": len(reqs),
        "cache_hits": cache_hits,
        "tracker": tracker,
        "results": ordered_results,
        "output_csv_path": str(out_path),
    }
