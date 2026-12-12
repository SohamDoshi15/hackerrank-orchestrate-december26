from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from creative_engine import build_creative_evidence
from creative_validator import validate_synthesis
from loader import DatasetLoader
from metrics import compute_case_candidates
from models import AllocationItem, ScopeRef
from nl_schema import ComparisonDraft, CreativeRecommendationDraft, EvidenceRefDraft, SynthesisResponse
from pipeline import OUTPUT_COLUMNS


def _parse_json_cell(raw: str, col: str) -> tuple[list[dict] | None, str | None]:
    try:
        val = json.loads(raw)
    except Exception as exc:
        return None, f"Invalid JSON in {col}: {exc}"
    if not isinstance(val, list):
        return None, f"{col} must be a JSON array"
    for item in val:
        if not isinstance(item, dict):
            return None, f"{col} elements must be JSON objects"
    return val, None


def evaluate_output_csv(
    output_csv_path: Path | str,
    requests_csv: str = "marketing_requests.csv",
    eval_dir: Path | str = Path(__file__).resolve().parent,
    loader: DatasetLoader | None = None,
) -> dict[str, Any]:
    """Independently reload dataset and serialized output.csv, running all financial, creative, and schema checks."""
    ds_loader = loader or DatasetLoader()
    expected_reqs = {r.case_id: r for r in ds_loader.load_all_requests(requests_csv)}
    out_path = Path(output_csv_path)
    out_dir = Path(eval_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    errors: list[dict[str, str]] = []
    case_rows: list[dict[str, Any]] = []

    with out_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != OUTPUT_COLUMNS:
            errors.append({"case_id": "__HEADER__", "category": "schema", "detail": f"Header {reader.fieldnames} != {OUTPUT_COLUMNS}"})
        rows = list(reader)

    seen_ids: set[str] = set()
    for row in rows:
        cid = row.get("case_id", "")
        if cid in seen_ids:
            errors.append({"case_id": cid, "category": "coverage", "detail": "Duplicate case_id"})
            continue
        seen_ids.add(cid)
        if cid not in expected_reqs:
            errors.append({"case_id": cid, "category": "coverage", "detail": "Unknown case_id not in requests"})
            continue

        req = expected_reqs[cid]
        bundle = ds_loader.load_case_bundle(cid, requests_csv)
        case_errs: list[tuple[str, str]] = []

        # Parse all 5 JSON columns
        parsed_json: dict[str, list[dict]] = {}
        for jcol in [
            "allocations_json",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
        ]:
            arr, jerr = _parse_json_cell(row.get(jcol, ""), jcol)
            if jerr or arr is None:
                case_errs.append(("schema", jerr or f"Missing {jcol}"))
                parsed_json[jcol] = []
            else:
                parsed_json[jcol] = arr

        # Parse unallocated_budget_usd
        try:
            unalloc = float(row.get("unallocated_budget_usd", ""))
            if math.isnan(unalloc) or math.isinf(unalloc):
                raise ValueError("NaN/Inf")
        except Exception as exc:
            case_errs.append(("schema", f"Invalid unallocated_budget_usd: {exc}"))
            unalloc = 0.0

        # Financial checks directly against CaseBundle
        alloc_objs: list[AllocationItem] = []
        scope_totals: dict[str, float] = defaultdict(float)
        ad_map = {a.ad_id: a for a in bundle.ads}
        scope_map = {s.scope_id: s for s in bundle.scopes}

        for a in parsed_json["allocations_json"]:
            try:
                aid = a["ad_variant_id"]
                sid = a["scope"]["scope_id"]
                amt = float(a["allocation_usd"])
                if amt <= 0 or math.isnan(amt) or math.isinf(amt):
                    case_errs.append(("financial", f"Invalid allocation_usd {amt}"))
                alloc_objs.append(AllocationItem(ad_variant_id=aid, scope=ScopeRef(scope_id=sid), allocation_usd=amt))
                ad = ad_map.get(aid)
                sc = scope_map.get(sid)
                if ad is None or ad.ad_source != "campaign":
                    case_errs.append(("financial", f"Unauthorized or peer ad '{aid}' allocated"))
                if sc is None or sc.eligible != 1 or sc.case_id != cid:
                    case_errs.append(("financial", f"Ineligible or unauthorized scope '{sid}' allocated"))
                lim = bundle.ad_limits.get((sid, aid))
                ad_cap = 0.0 if (lim and lim.remaining_capacity == 0) else (lim.max_spend_usd if lim else None)
                if ad_cap is not None and amt > ad_cap + 1e-6:
                    case_errs.append(("financial", f"Allocation {amt} exceeds ad cap {ad_cap} for {(aid, sid)}"))
                scope_totals[sid] += amt
            except Exception as exc:
                case_errs.append(("schema", f"Malformed allocation item: {exc}"))

        for sid, stot in scope_totals.items():
            sc = scope_map.get(sid)
            if sc and sc.max_spend_usd is not None and stot > sc.max_spend_usd + 1e-6:
                case_errs.append(("financial", f"Scope {sid} total {stot} exceeds shared cap {sc.max_spend_usd}"))

        tot_alloc = round(sum(a.allocation_usd for a in alloc_objs), 2)
        if round(tot_alloc + unalloc, 2) != round(req.budget_usd, 2) or unalloc < -1e-6:
            case_errs.append(("financial", f"Budget reconciliation failed: {tot_alloc} + {unalloc} != {req.budget_usd}"))

        # Independently recompute non-NL metrics (for deterministic cases) and verify decision_metrics_json statuses
        if not (req.objective == "net_value" and req.outcome_value_usd is None):
            indep_cands = {
                (c.ad_variant_id, c.scope_id): c
                for c in compute_case_candidates(bundle)
            }
            for dm in parsed_json["decision_metrics_json"]:
                try:
                    k = (dm["ad_variant_id"], dm["scope"]["scope_id"])
                    ic = indep_cands.get(k)
                    if ic is None:
                        case_errs.append(("financial", f"Unknown candidate {k} in decision_metrics_json"))
                        continue
                    if dm["primary"]["status"] != ic.primary.status:
                        case_errs.append(("financial", f"Primary status mismatch for {k}"))
                    if dm["secondary"]["status"] != ic.secondary.status or dm["secondary"]["meets_limit"] != ic.secondary.meets_limit:
                        case_errs.append(("financial", f"Secondary status/meets_limit mismatch for {k}"))
                except Exception as exc:
                    case_errs.append(("schema", f"Malformed decision_metrics item: {exc}"))

        # Creative & provenance validation via creative_validator
        try:
            creative_sum = build_creative_evidence(bundle, unalloc)
            syn_draft = SynthesisResponse(
                creative_recommendations=[CreativeRecommendationDraft(**x) for x in parsed_json["creative_recommendations_json"]],
                comparisons=[ComparisonDraft(**x) for x in parsed_json["comparisons_json"]],
                evidence_refs=[EvidenceRefDraft(**x) for x in parsed_json["evidence_refs_json"]],
                rationale=row.get("rationale", ""),
            )
            val_syn = validate_synthesis(bundle, creative_sum, syn_draft, media_inspected_ads=set())
            for fnd in val_syn.findings:
                if not fnd.valid and fnd.claim_type != "visual_audio":
                    case_errs.append(("creative", f"{fnd.claim_location}: {fnd.reason}"))
        except Exception as exc:
            case_errs.append(("creative", f"Creative validation error: {exc}"))

        for cat, det in case_errs:
            errors.append({"case_id": cid, "category": cat, "detail": det})
        case_rows.append(
            {
                "case_id": cid,
                "verdict": "PASS" if not case_errs else "FAIL",
                "allocated_usd": tot_alloc,
                "unallocated_budget_usd": unalloc,
                "error_count": len(case_errs),
            }
        )

    for missing_cid in sorted(set(expected_reqs.keys()) - seen_ids):
        errors.append({"case_id": missing_cid, "category": "coverage", "detail": "Missing case_id in output.csv"})

    passed = len(errors) == 0 and len(seen_ids) == len(expected_reqs)

    # Write machine-readable artifacts
    with (out_dir / "case_results.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "verdict", "allocated_usd", "unallocated_budget_usd", "error_count"], lineterminator="\n")
        w.writeheader()
        w.writerows(case_rows)

    with (out_dir / "verification_errors.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "category", "detail"], lineterminator="\n")
        w.writeheader()
        w.writerows(errors)

    summary = {
        "passed": passed,
        "expected_cases": len(expected_reqs),
        "total_cases": len(seen_ids),
        "pass_count": sum(1 for r in case_rows if r["verdict"] == "PASS"),
        "fail_count": sum(1 for r in case_rows if r["verdict"] == "FAIL"),
        "error_count": len(errors),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# Independent Output Evaluation Report",
        "",
        f"- **Final Verdict**: {'PASS' if passed else 'FAIL'}",
        f"- **Expected Cases**: {summary['expected_cases']}",
        f"- **Processed Unique Cases**: {summary['total_cases']}",
        f"- **Passed Cases**: {summary['pass_count']}",
        f"- **Failed Cases**: {summary['fail_count']}",
        f"- **Total Verification Errors**: {summary['error_count']}",
        "",
        "## Per-Case Verdicts",
        "",
        "| case_id | verdict | allocated_usd | unallocated_budget_usd | error_count |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in case_rows:
        md_lines.append(
            f"| {r['case_id']} | {r['verdict']} | {r['allocated_usd']} | {r['unallocated_budget_usd']} | {r['error_count']} |"
        )
    (out_dir / "evaluation.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary
