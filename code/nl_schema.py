from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


ExtractionConfidence = Literal["EXPLICIT", "INFERRED", "AMBIGUOUS"]
ValidationStatus = Literal["UNVERIFIED", "VERIFIED", "REJECTED"]


class StructuredEvidenceRef(BaseModel):
    source_record_id: str
    source_field: str
    entity_ref: str | None = None
    extracted_value: str


class ExtractedPerAdContribution(BaseModel):
    value_usd: float
    effective_date: str | None = None
    effective_date_evidence: StructuredEvidenceRef | None = None
    includes_incentive: bool = False
    original_text_evidence: str
    entity_ref: str
    confidence: ExtractionConfidence
    validation_status: ValidationStatus = "UNVERIFIED"
    rejection_reason: str | None = None


class ExtractedReservationOption(BaseModel):
    reservation_price_usd: float
    scope_id: str | None = None
    original_text_evidence: str
    entity_ref: str
    confidence: ExtractionConfidence
    validation_status: ValidationStatus = "UNVERIFIED"
    rejection_reason: str | None = None


class ExtractedIncentiveRule(BaseModel):
    apply_incentive_subtraction: bool
    incentive_cost_usd: float | None = None
    original_text_evidence: str
    entity_ref: str | None = None
    confidence: ExtractionConfidence
    validation_status: ValidationStatus = "UNVERIFIED"
    rejection_reason: str | None = None


class ExtractedIntConstraint(BaseModel):
    value: int
    original_text_evidence: str
    entity_ref: str | None = None
    confidence: ExtractionConfidence
    validation_status: ValidationStatus = "UNVERIFIED"
    rejection_reason: str | None = None


class ExtractedDateConstraint(BaseModel):
    date_iso: str
    kind: Literal["effective_date", "test_deadline", "decision_deadline", "as_of"]
    original_text_evidence: str = ""
    structured_evidence: StructuredEvidenceRef | None = None
    entity_ref: str | None = None
    confidence: ExtractionConfidence
    validation_status: ValidationStatus = "UNVERIFIED"
    rejection_reason: str | None = None


class ExtractedTestFees(BaseModel):
    per_arm_cost_usd: float | None = None
    one_time_fee_usd: float | None = None
    total_test_cost_usd: float | None = None
    available_testing_budget_usd: float | None = None
    original_text_evidence: str
    entity_ref: str | None = None
    confidence: ExtractionConfidence
    validation_status: ValidationStatus = "UNVERIFIED"
    rejection_reason: str | None = None


class ExtractedTextRule(BaseModel):
    value: str
    original_text_evidence: str
    entity_ref: str | None = None
    confidence: ExtractionConfidence
    validation_status: ValidationStatus = "UNVERIFIED"
    rejection_reason: str | None = None


class NLInstructionExtraction(BaseModel):
    per_ad_contributions: list[ExtractedPerAdContribution] = Field(default_factory=list)
    reservation_mode: bool = False
    reservation_options: list[ExtractedReservationOption] = Field(default_factory=list)
    incentive_rule: ExtractedIncentiveRule | None = None
    min_confirmed_outcomes: ExtractedIntConstraint | None = None
    dates: list[ExtractedDateConstraint] = Field(default_factory=list)
    test_fees: ExtractedTestFees | None = None
    required_markets: list[ExtractedTextRule] = Field(default_factory=list)
    creative_instructions: list[ExtractedTextRule] = Field(default_factory=list)
    comparison_requirements: list[ExtractedTextRule] = Field(default_factory=list)


class FinancialExtractionResponse(BaseModel):
    """Dedicated financial-only extraction schema for shadow evaluation (excludes creative/comparisons/rationale)."""

    per_ad_contributions: list[ExtractedPerAdContribution] = Field(default_factory=list)
    reservation_mode: bool = False
    reservation_options: list[ExtractedReservationOption] = Field(default_factory=list)
    incentive_rule: ExtractedIncentiveRule | None = None
    min_confirmed_outcomes: ExtractedIntConstraint | None = None
    dates: list[ExtractedDateConstraint] = Field(default_factory=list)
    test_fees: ExtractedTestFees | None = None

    def to_nl_extraction(self) -> NLInstructionExtraction:
        return NLInstructionExtraction(
            per_ad_contributions=self.per_ad_contributions,
            reservation_mode=self.reservation_mode,
            reservation_options=self.reservation_options,
            incentive_rule=self.incentive_rule,
            min_confirmed_outcomes=self.min_confirmed_outcomes,
            dates=self.dates,
            test_fees=self.test_fees,
        )


class CreativeRecommendationDraft(BaseModel):
    ad_variant_id: str | None = None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str
    source_id: str | None = None


class ComparisonDraft(BaseModel):
    status: Literal["analyzed", "proposed"]
    comparison_id: str | None = None
    arms: list[str] = Field(default_factory=list)
    varied: list[str] = Field(default_factory=list)
    held_fixed: list[str] = Field(default_factory=list)
    finding: str | None = None
    decision_rule: str | None = None


class EvidenceRefDraft(BaseModel):
    source_id: str
    detail: str


class MediaObservationDraft(BaseModel):
    ad_id: str
    observed_details: str
    interpretation: str = ""


class SynthesisResponse(BaseModel):
    """Strict Stage 5B creative synthesis schema. Never includes allocations or decision metrics."""

    creative_recommendations: list[CreativeRecommendationDraft] = Field(default_factory=list)
    comparisons: list[ComparisonDraft] = Field(default_factory=list)
    evidence_refs: list[EvidenceRefDraft] = Field(default_factory=list)
    media_observations: list[MediaObservationDraft] = Field(default_factory=list)
    rationale: str = ""


class LLMCaseInterpretation(BaseModel):
    """Strict LLM response schema. Never includes allocations or decision_metrics."""

    nl_extractions: NLInstructionExtraction = Field(default_factory=NLInstructionExtraction)
    creative_recommendations: list[CreativeRecommendationDraft] = Field(default_factory=list)
    comparisons: list[ComparisonDraft] = Field(default_factory=list)
    evidence_refs: list[EvidenceRefDraft] = Field(default_factory=list)
    rationale: str = ""


class ValidatedNLParams(BaseModel):
    per_ad_contributions: dict[str, float] = Field(default_factory=dict)
    reservation_mode: bool = False
    reservation_prices: dict[str, float] = Field(default_factory=dict)
    apply_incentive_subtraction: bool = True
    incentive_rule_verified: bool = True
    validated_extraction: NLInstructionExtraction
    provenance: list[dict] = Field(default_factory=list)
    rejected_items: list[dict] = Field(default_factory=list)
