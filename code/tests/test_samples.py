from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from allocator import allocate_budget
from loader import DEFAULT_DATASET_DIR, DatasetLoader
from metrics import compute_case_candidates
from verifier import verify_case_decision


def _load_sample_expected() -> dict[str, dict]:
    path = DEFAULT_DATASET_DIR / "sample_output.csv"
    with path.open("r", encoding="utf-8", newline="") as f:
        return {row["case_id"]: row for row in csv.DictReader(f)}


LOADER = DatasetLoader()
SAMPLE_REQUESTS = LOADER.load_all_requests("sample_marketing_requests.csv")
SAMPLE_EXPECTED = _load_sample_expected()


@pytest.mark.parametrize("req", SAMPLE_REQUESTS, ids=[r.case_id for r in SAMPLE_REQUESTS])
def test_sample_case_deterministic(req) -> None:
    bundle = LOADER.load_case_bundle(req.case_id, csv_filename="sample_marketing_requests.csv")
    candidates = compute_case_candidates(bundle)
    allocs, unalloc = allocate_budget(req, candidates)

    # Verifier must pass cleanly
    errors = verify_case_decision(bundle, candidates, allocs, unalloc)
    assert errors == [], f"{req.case_id} verifier errors: {errors}"

    exp_row = SAMPLE_EXPECTED[req.case_id]
    exp_allocs = sorted(
        [(a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in json.loads(exp_row["allocations_json"])]
    )
    act_allocs = sorted(
        [(a.ad_variant_id, a.scope.scope_id, float(a.allocation_usd)) for a in allocs]
    )
    exp_unalloc = float(exp_row["unallocated_budget_usd"])

    assert act_allocs == exp_allocs, (
        f"{req.case_id} allocation mismatch: expected={exp_allocs}, actual={act_allocs}"
    )
    assert float(unalloc) == pytest.approx(exp_unalloc, abs=1e-2), (
        f"{req.case_id} unallocated mismatch: expected={exp_unalloc}, actual={unalloc}"
    )

    cand_map = {(c.ad_variant_id, c.scope_id): c for c in candidates}
    for ed in json.loads(exp_row["decision_metrics_json"]):
        key = (ed["ad_variant_id"], ed["scope"]["scope_id"])
        assert key in cand_map, f"{req.case_id} missing candidate {key}"
        c = cand_map[key]
        assert c.primary.status == ed["primary"]["status"], f"{req.case_id} {key} primary status"
        if ed["primary"]["value"] is None:
            assert c.primary.value is None
        else:
            assert float(c.primary.value) == pytest.approx(float(ed["primary"]["value"]), abs=0.02)
        assert c.secondary.status == ed["secondary"]["status"], f"{req.case_id} {key} secondary status"
        if ed["secondary"]["value"] is None:
            assert c.secondary.value is None
        else:
            assert float(c.secondary.value) == pytest.approx(float(ed["secondary"]["value"]), abs=0.02)
        assert c.secondary.meets_limit == ed["secondary"]["meets_limit"], f"{req.case_id} {key} meets_limit"
