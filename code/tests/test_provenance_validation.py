from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from loader import DatasetLoader
from nl_schema import (
    ExtractedDateConstraint,
    ExtractedIncentiveRule,
    ExtractedPerAdContribution,
    NLInstructionExtraction,
    StructuredEvidenceRef,
)
from nl_validator import validate_nl_extractions

LOADER = DatasetLoader()


def test_valid_ad_limits_effective_on_structured_evidence() -> None:
    bundle = LOADER.load_case_bundle("case_59", "marketing_requests.csv")
    lim_101 = next(lim for (_, aid), lim in bundle.ad_limits.items() if aid == "ad_101")
    ext = NLInstructionExtraction(
        per_ad_contributions=[
            ExtractedPerAdContribution(
                value_usd=9.2,
                effective_date=lim_101.effective_on,
                effective_date_evidence=StructuredEvidenceRef(
                    source_record_id=lim_101.limit_id,
                    source_field="ad_limits.effective_on",
                    entity_ref="ad_101",
                    extracted_value=lim_101.effective_on,
                ),
                original_text_evidence=lim_101.reason,
                entity_ref="ad_101",
                confidence="EXPLICIT",
            )
        ]
    )
    v = validate_nl_extractions(bundle, ext)
    assert v.per_ad_contributions == {"ad_101": 9.2}
    assert v.rejected_items == []


def test_valid_as_of_and_decision_deadline_structured_evidence() -> None:
    bundle = LOADER.load_case_bundle("case_59", "marketing_requests.csv")
    req = bundle.request
    ext = NLInstructionExtraction(
        dates=[
            ExtractedDateConstraint(
                date_iso=req.as_of,
                kind="as_of",
                structured_evidence=StructuredEvidenceRef(
                    source_record_id=req.case_id,
                    source_field="request.as_of",
                    extracted_value=req.as_of,
                ),
                confidence="EXPLICIT",
            ),
            ExtractedDateConstraint(
                date_iso=req.decision_deadline,
                kind="decision_deadline",
                structured_evidence=StructuredEvidenceRef(
                    source_record_id=req.case_id,
                    source_field="request.decision_deadline",
                    extracted_value=req.decision_deadline,
                ),
                confidence="EXPLICIT",
            ),
        ]
    )
    v = validate_nl_extractions(bundle, ext)
    assert all(d.validation_status == "VERIFIED" for d in v.validated_extraction.dates)
    assert v.rejected_items == []


def test_reject_date_copied_from_another_ad_record() -> None:
    bundle = LOADER.load_case_bundle("case_59", "marketing_requests.csv")
    lim_101 = next(lim for (_, aid), lim in bundle.ad_limits.items() if aid == "ad_101")
    lim_102 = next(lim for (_, aid), lim in bundle.ad_limits.items() if aid == "ad_102")
    ext = NLInstructionExtraction(
        per_ad_contributions=[
            ExtractedPerAdContribution(
                value_usd=9.2,
                effective_date=lim_102.effective_on,
                effective_date_evidence=StructuredEvidenceRef(
                    source_record_id=lim_102.limit_id,
                    source_field="ad_limits.effective_on",
                    entity_ref="ad_102",
                    extracted_value=lim_102.effective_on,
                ),
                original_text_evidence=lim_101.reason,
                entity_ref="ad_101",
                confidence="EXPLICIT",
            )
        ]
    )
    v = validate_nl_extractions(bundle, ext)
    assert v.per_ad_contributions == {}
    assert v.validated_extraction.per_ad_contributions[0].validation_status == "REJECTED"


def test_reject_date_from_other_client_fabricated_id_and_unauthorized_field() -> None:
    bundle = LOADER.load_case_bundle("case_59", "marketing_requests.csv")
    other = LOADER.load_case_bundle("case_36", "marketing_requests.csv")
    ext = NLInstructionExtraction(
        dates=[
            ExtractedDateConstraint(
                date_iso=other.request.as_of,
                kind="as_of",
                structured_evidence=StructuredEvidenceRef(
                    source_record_id=other.request.case_id,
                    source_field="request.as_of",
                    extracted_value=other.request.as_of,
                ),
                confidence="EXPLICIT",
            ),
            ExtractedDateConstraint(
                date_iso=bundle.request.as_of,
                kind="effective_date",
                structured_evidence=StructuredEvidenceRef(
                    source_record_id="ad-limit_999999",
                    source_field="ad_limits.effective_on",
                    entity_ref="ad_101",
                    extracted_value=bundle.request.as_of,
                ),
                confidence="EXPLICIT",
            ),
            ExtractedDateConstraint(
                date_iso=bundle.request.as_of,
                kind="effective_date",
                structured_evidence=StructuredEvidenceRef(
                    source_record_id=bundle.request.case_id,
                    source_field="delivery_report.spend_usd",
                    extracted_value=bundle.request.as_of,
                ),
                confidence="EXPLICIT",
            ),
        ]
    )
    v = validate_nl_extractions(bundle, ext)
    assert all(d.validation_status == "REJECTED" for d in v.validated_extraction.dates)
    assert len(v.rejected_items) == 3


def test_reject_date_conflicting_with_prose_and_effective_after_as_of() -> None:
    bundle = LOADER.load_case_bundle("case_36", "marketing_requests.csv")
    # case_36 prose says effective on 2026-12-15; structured evidence trying to claim 2026-12-16 conflicts
    ext = NLInstructionExtraction(
        per_ad_contributions=[
            ExtractedPerAdContribution(
                value_usd=22.0,
                effective_date="2026-12-16",
                effective_date_evidence=StructuredEvidenceRef(
                    source_record_id="case_36",
                    source_field="request.as_of",
                    extracted_value="2026-12-16",
                ),
                original_text_evidence=bundle.request.question,
                entity_ref="ad_09",
                confidence="EXPLICIT",
            ),
            ExtractedPerAdContribution(
                value_usd=25.0,
                effective_date="2099-01-01",
                original_text_evidence=bundle.request.question,
                entity_ref="ad_11",
                confidence="EXPLICIT",
            ),
        ]
    )
    v = validate_nl_extractions(bundle, ext)
    assert v.per_ad_contributions == {}
    assert len(v.rejected_items) == 2


def test_ambiguous_incentive_rule_remains_rejected() -> None:
    bundle = LOADER.load_case_bundle("case_59", "marketing_requests.csv")
    ext = NLInstructionExtraction(
        incentive_rule=ExtractedIncentiveRule(
            apply_incentive_subtraction=True,
            incentive_cost_usd=bundle.request.incentive_cost_usd,
            original_text_evidence="subtract the per-order incentive in this request",
            confidence="AMBIGUOUS",
        )
    )
    v = validate_nl_extractions(bundle, ext)
    assert v.validated_extraction.incentive_rule is not None
    assert v.validated_extraction.incentive_rule.validation_status == "REJECTED"


def test_prose_date_with_null_and_with_consistent_structured_evidence() -> None:
    bundle = LOADER.load_case_bundle("case_36", "marketing_requests.csv")
    # 1. Prose date with null structured evidence -> accepted
    ext_null = NLInstructionExtraction(
        per_ad_contributions=[
            ExtractedPerAdContribution(
                value_usd=22.0,
                effective_date="2026-12-15",
                effective_date_evidence=None,
                original_text_evidence=bundle.request.question,
                entity_ref="ad_09",
                confidence="EXPLICIT",
            )
        ]
    )
    v1 = validate_nl_extractions(bundle, ext_null)
    assert v1.per_ad_contributions == {"ad_09": 22.0}

    # 2. Prose date with unnecessary but correct structured evidence -> accepted
    ext_agree = NLInstructionExtraction(
        dates=[
            ExtractedDateConstraint(
                date_iso="2026-12-15",
                kind="effective_date",
                original_text_evidence="effective on 2026-12-15",
                structured_evidence=None,
                confidence="EXPLICIT",
            )
        ]
    )
    assert validate_nl_extractions(bundle, ext_agree).validated_extraction.dates[0].validation_status == "VERIFIED"

    # Conflict between prose ("2026-12-15") and structured ("2026-12-16") -> rejected!
    ext_both = NLInstructionExtraction(
        dates=[
            ExtractedDateConstraint(
                date_iso="2026-12-16",
                kind="as_of",
                original_text_evidence="effective on 2026-12-15",
                structured_evidence=StructuredEvidenceRef(
                    source_record_id="case_36",
                    source_field="request.as_of",
                    extracted_value="2026-12-16",
                ),
                confidence="EXPLICIT",
            )
        ]
    )
    v_conflict = validate_nl_extractions(bundle, ext_both)
    assert v_conflict.validated_extraction.dates[0].validation_status == "REJECTED"

    # Consistent prose + structured evidence -> accepted (using case_59 as_of)
    b59 = LOADER.load_case_bundle("case_59", "marketing_requests.csv")
    lim_101 = next(lim for (_, aid), lim in b59.ad_limits.items() if aid == "ad_101")
    ext_consistent = NLInstructionExtraction(
        per_ad_contributions=[
            ExtractedPerAdContribution(
                value_usd=9.2,
                effective_date=lim_101.effective_on,
                effective_date_evidence=StructuredEvidenceRef(
                    source_record_id=lim_101.limit_id,
                    source_field="ad_limits.effective_on",
                    entity_ref="ad_101",
                    extracted_value=lim_101.effective_on,
                ),
                original_text_evidence=lim_101.reason,
                entity_ref="ad_101",
                confidence="EXPLICIT",
            )
        ]
    )
    assert validate_nl_extractions(b59, ext_consistent).per_ad_contributions == {"ad_101": 9.2}


def test_effective_on_alias_accepted_and_normalized_and_mismatches_rejected() -> None:
    bundle = LOADER.load_case_bundle("case_59", "marketing_requests.csv")
    lim_101 = next(lim for (_, aid), lim in bundle.ad_limits.items() if aid == "ad_101")
    lim_102 = next(lim for (_, aid), lim in bundle.ad_limits.items() if aid == "ad_102")

    # 1. Exact matching record with 'effective_on' alias -> accepted & normalized
    ext_ok = NLInstructionExtraction(
        per_ad_contributions=[
            ExtractedPerAdContribution(
                value_usd=9.2,
                effective_date=lim_101.effective_on,
                effective_date_evidence=StructuredEvidenceRef(
                    source_record_id=lim_101.limit_id,
                    source_field="effective_on",
                    entity_ref="ad_101",
                    extracted_value=lim_101.effective_on,
                ),
                original_text_evidence=lim_101.reason,
                entity_ref="ad_101",
                confidence="EXPLICIT",
            )
        ]
    )
    v_ok = validate_nl_extractions(bundle, ext_ok)
    assert v_ok.per_ad_contributions == {"ad_101": 9.2}
    assert v_ok.validated_extraction.per_ad_contributions[0].effective_date_evidence.source_field == "ad_limits.effective_on"

    # 2. Alias with wrong limit_id, wrong ad_id, incorrect date, or cross-case scope -> rejected
    other_bundle = LOADER.load_case_bundle("case_145", "marketing_requests.csv")
    other_lim = next(iter(other_bundle.ad_limits.values()))
    bad_refs = [
        StructuredEvidenceRef(source_record_id="ad-limit_9999", source_field="effective_on", entity_ref="ad_101", extracted_value=lim_101.effective_on),
        StructuredEvidenceRef(source_record_id=lim_102.limit_id, source_field="effective_on", entity_ref="ad_101", extracted_value=lim_101.effective_on),
        StructuredEvidenceRef(source_record_id=other_lim.limit_id, source_field="effective_on", entity_ref="ad_101", extracted_value=other_lim.effective_on),
        StructuredEvidenceRef(source_record_id=lim_101.limit_id, source_field="effective_on", entity_ref="ad_101", extracted_value="2020-01-01"),
    ]
    for bad_ref in bad_refs:
        ext_bad = NLInstructionExtraction(
            per_ad_contributions=[
                ExtractedPerAdContribution(
                    value_usd=9.2,
                    effective_date=bad_ref.extracted_value,
                    effective_date_evidence=bad_ref,
                    original_text_evidence=lim_101.reason,
                    entity_ref="ad_101",
                    confidence="EXPLICIT",
                )
            ]
        )
        v_bad = validate_nl_extractions(bundle, ext_bad)
        assert v_bad.per_ad_contributions == {}
        assert v_bad.validated_extraction.per_ad_contributions[0].validation_status == "REJECTED"
