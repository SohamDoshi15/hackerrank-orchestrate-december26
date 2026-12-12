from __future__ import annotations

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from llm_adapter import MockLLMAdapter
from loader import DatasetLoader
from nl_validator import validate_nl_extractions
from verifier import verify_case_decision

LOADER = DatasetLoader()


def test_mandatory_validated_params_enforced_for_nl_net_value_and_optional_for_deterministic() -> None:
    # 1. NL net_value case (outcome_value_usd=None) omitting validated_params -> MUST fail
    b36 = LOADER.load_case_bundle("case_36", "marketing_requests.csv")
    errs_missing = verify_case_decision(b36, [], [], b36.request.budget_usd)
    assert any("validated_params is mandatory" in e for e in errs_missing)

    # 2. Deterministic sample case (cost_per_outcome) omitting validated_params -> allowed
    b01 = LOADER.load_case_bundle("case_01", "sample_marketing_requests.csv")
    errs_det = verify_case_decision(b01, [], [], b01.request.budget_usd)
    assert not any("validated_params is mandatory" in e for e in errs_det)


def test_source_id_tampering_vectors_all_rejected_by_verifier() -> None:
    bundle = LOADER.load_case_bundle("case_59", "marketing_requests.csv")
    interp, _ = MockLLMAdapter().interpret_case(bundle)
    vp = validate_nl_extractions(bundle, interp.nl_extractions)
    lim_101 = next(lim for (_, aid), lim in bundle.ad_limits.items() if aid == "ad_101")
    lim_102 = next(lim for (_, aid), lim in bundle.ad_limits.items() if aid == "ad_102")

    # Ensure effective_date_evidence is present for tampering tests
    from nl_schema import StructuredEvidenceRef

    base_ev = StructuredEvidenceRef(
        source_record_id=lim_101.limit_id,
        source_field="ad_limits.effective_on",
        entity_ref="ad_101",
        extracted_value=lim_101.effective_on,
    )

    # 1. Valid source_record_id replaced by another valid but unrelated ID (lim_102 for ad_101)
    t1 = vp.model_copy(deep=True)
    t1.validated_extraction.per_ad_contributions[0].effective_date = lim_101.effective_on
    t1.validated_extraction.per_ad_contributions[0].effective_date_evidence = base_ev.model_copy(
        update={"source_record_id": lim_102.limit_id}
    )
    assert any("Tampered/ungrounded effective_date_evidence" in e for e in verify_case_decision(bundle, [], [], bundle.request.budget_usd, validated_params=t1))

    # 2. Valid source_record_id replaced by fabricated ID
    t2 = vp.model_copy(deep=True)
    t2.validated_extraction.per_ad_contributions[0].effective_date = lim_101.effective_on
    t2.validated_extraction.per_ad_contributions[0].effective_date_evidence = base_ev.model_copy(
        update={"source_record_id": "ad-limit_999999"}
    )
    assert any("Tampered/ungrounded effective_date_evidence" in e for e in verify_case_decision(bundle, [], [], bundle.request.budget_usd, validated_params=t2))

    # 3. Source ID changed while extracted value remains identical (lim_102 has same effective_on & $135)
    t3 = vp.model_copy(deep=True)
    t3.validated_extraction.per_ad_contributions[0].effective_date = lim_102.effective_on
    t3.validated_extraction.per_ad_contributions[0].effective_date_evidence = base_ev.model_copy(
        update={"source_record_id": lim_102.limit_id, "extracted_value": lim_102.effective_on}
    )
    assert any("Tampered/ungrounded effective_date_evidence" in e for e in verify_case_decision(bundle, [], [], bundle.request.budget_usd, validated_params=t3))

    # 4. Ad reference changed while source ID / evidence remains unchanged
    t4 = vp.model_copy(deep=True)
    t4.validated_extraction.reservation_options[0].entity_ref = "ad_102"
    assert any("Reservation price" in e for e in verify_case_decision(bundle, [], [], bundle.request.budget_usd, validated_params=t4))

    # 5. Scope reference changed while source ID / evidence remains unchanged
    t5 = vp.model_copy(deep=True)
    t5.validated_extraction.reservation_options[0].scope_id = "scope_341"
    assert any("Reservation price" in e for e in verify_case_decision(bundle, [], [], bundle.request.budget_usd, validated_params=t5))


def test_case_bundle_is_immutable() -> None:
    bundle = LOADER.load_case_bundle("case_59", "marketing_requests.csv")
    with pytest.raises(ValidationError):
        bundle.request.budget_usd = 999999.0  # type: ignore[misc]
    first_lim = next(iter(bundle.ad_limits.values()))
    with pytest.raises(ValidationError):
        first_lim.max_spend_usd = 999999.0  # type: ignore[misc]
