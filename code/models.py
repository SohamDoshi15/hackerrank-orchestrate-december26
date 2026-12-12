from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


MetricStatus = Literal[
    "confirmed",
    "pending",
    "unavailable",
    "partial_window",
    "projected",
]


class RequestRecord(BaseModel):
    model_config = ConfigDict(frozen=True)
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"]
    success_event: str
    outcome_value_usd: float | None = None
    incentive_cost_usd: float | None = None
    secondary_metric: str
    secondary_operator: Literal["<=", ">="]
    secondary_limit_pct: float


class CampaignBrief(BaseModel):
    model_config = ConfigDict(frozen=True)
    campaign_id: str
    title: str
    raw_markdown: str
    file_path: str


class AdRecord(BaseModel):
    model_config = ConfigDict(frozen=True)
    ad_id: str
    campaign_id: str
    ad_copy: str | None = None
    cta: str | None = None
    media_path: str
    ad_source: Literal["campaign", "peer"]
    brand: str


class ScopeRecord(BaseModel):
    model_config = ConfigDict(frozen=True)
    scope_id: str
    case_id: str | None = None
    country: str
    region: str | None = None
    audience: str
    platform: str
    channel: str
    device: str | None = None
    os: str | None = None
    language: str | None = None
    age_band: str | None = None
    eligible: int | None = None
    max_spend_usd: float | None = None


class DeliveryRecord(BaseModel):
    model_config = ConfigDict(frozen=True)
    delivery_id: str
    scope_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: int
    video_starts: int | None = None
    spend_usd: float
    ad_id: str


class OutcomeSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)
    report_id: str
    delivery_id: str
    event: str
    stage: str
    count: int | None = None
    reported_on: str
    settles_on: str | None = None
    measurement_definition: str | None = None


class SecondarySnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)
    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None = None
    denominator: int | None = None
    window_days: int
    reported_on: str
    settles_on: str | None = None


class AdLimitSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: float | None = None
    remaining_capacity: int | None = None
    effective_on: str
    reported_on: str
    reason: str


class ABTestRecord(BaseModel):
    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str


class VideoSegmentMetric(BaseModel):
    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int
    reported_on: str


class CreativeAsset(BaseModel):
    ad_id: str
    media_path: str
    resolved_path: str
    media_type: Literal["image", "video", "other"]
    exists: bool


class PrimaryMetricResult(BaseModel):
    name: str
    value: float | int | None = None
    unit: Literal["USD", "count"]
    status: MetricStatus


class SecondaryMetricResult(BaseModel):
    name: str
    value: float | None = None
    unit: Literal["percent"] = "percent"
    numerator: int | None = None
    denominator: int | None = None
    status: MetricStatus
    operator: Literal["<=", ">="]
    limit: float
    meets_limit: bool | None = None


class CandidateMetrics(BaseModel):
    ad_variant_id: str
    scope_id: str
    spend_usd: float
    qualifying_outcomes: int | None = None
    primary: PrimaryMetricResult
    secondary: SecondaryMetricResult
    eligible: bool
    ad_source: Literal["campaign", "peer"]
    scope_max_spend_usd: float | None = None
    ad_max_spend_usd: float | None = None
    effective_cap_usd: float | None = None
    delivery_ids: list[str] = Field(default_factory=list)
    outcome_report_ids: list[str] = Field(default_factory=list)
    secondary_report_ids: list[str] = Field(default_factory=list)
    ad_limit_id: str | None = None
    projected_outcomes: int | None = None
    is_reservation_option: bool = False
    reservation_price_usd: float | None = None


class ScopeRef(BaseModel):
    scope_id: str


class AllocationItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float


class DecisionMetricItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    spend_usd: float
    qualifying_outcomes: int | None = None
    primary: PrimaryMetricResult
    secondary: SecondaryMetricResult


class CaseBundle(BaseModel):
    model_config = ConfigDict(frozen=True)
    request: RequestRecord
    brief: CampaignBrief
    ads: list[AdRecord]
    scopes: list[ScopeRecord]
    deliveries: list[DeliveryRecord]
    outcomes: dict[str, OutcomeSnapshot]
    secondary_reports: dict[str, SecondarySnapshot]
    ad_limits: dict[tuple[str, str], AdLimitSnapshot]
    ab_tests: list[ABTestRecord]
    video_metrics: list[VideoSegmentMetric]


StatisticalClassification = Literal[
    "causal_supported",
    "statistical_association",
    "observed_difference_only",
    "insufficient_sample",
    "inconclusive_or_unavailable",
]

ExperimentStatus = Literal[
    "completed",
    "pending_arm",
    "inconclusive_confounded",
    "incompatible_design",
    "unavailable",
]


class ABArmSummary(BaseModel):
    model_config = ConfigDict(frozen=True)
    arm_id: str
    ad_ids: list[str] = Field(default_factory=list)
    delivery_ids: list[str] = Field(default_factory=list)
    impressions: int = 0
    clicks: int = 0
    spend_usd: float = 0.0
    qualifying_outcomes: int | None = None
    cost_per_outcome: float | None = None
    primary_status: MetricStatus
    secondary_numerator: int | None = None
    secondary_denominator: int | None = None
    secondary_rate_pct: float | None = None
    secondary_status: MetricStatus
    meets_limit: bool | None = None
    window_days: int | None = None
    measurement_definition: str | None = None


class ABComparisonSummary(BaseModel):
    model_config = ConfigDict(frozen=True)
    comparison_id: str
    arms: list[ABArmSummary] = Field(default_factory=list)
    experiment_status: ExperimentStatus
    classification: StatisticalClassification
    is_randomized: bool = False
    is_confounded: bool = False
    confounding_factors: list[str] = Field(default_factory=list)
    windows_comparable: bool = True
    definitions_comparable: bool = True
    statistical_method: str | None = None
    p_value: float | None = None
    metric_tested: str | None = None


class VideoSegmentSummary(BaseModel):
    model_config = ConfigDict(frozen=True)
    segment_report_id: str
    delivery_id: str
    ad_id: str
    segment_start_ms: int
    segment_end_ms: int
    timestamp_range: str
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int
    cta_clicks_per_100_starts: float | None = None
    completion_rate_pct: float | None = None


class TestFeasibilitySummary(BaseModel):
    model_config = ConfigDict(frozen=True)
    estimated_cost_usd: float | None = None
    available_for_test_usd: float
    fits_budget: bool | None = None
    fits_deadline: bool | None = None
    min_outcomes_required: int | None = None
    test_deadline: str | None = None
    fees_verified: bool = False


class CreativeEvidenceSummary(BaseModel):
    model_config = ConfigDict(frozen=True)
    ab_comparisons: list[ABComparisonSummary] = Field(default_factory=list)
    video_segments: list[VideoSegmentSummary] = Field(default_factory=list)
    test_feasibility: TestFeasibilitySummary


class ClaimValidationFinding(BaseModel):
    model_config = ConfigDict(frozen=True)
    claim_location: str
    claim_type: Literal["descriptive", "statistical", "causal", "hypothetical", "visual_audio", "provenance", "feasibility"]
    valid: bool
    reason: str
    entity_ref: str | None = None
    source_id: str | None = None


class ValidatedSynthesis(BaseModel):
    model_config = ConfigDict(frozen=True)
    creative_recommendations: list[dict] = Field(default_factory=list)
    comparisons: list[dict] = Field(default_factory=list)
    evidence_refs: list[dict] = Field(default_factory=list)
    rationale: str = ""
    creative_confidence: Literal["HIGH", "MEDIUM", "LOW"] = "LOW"
    synthesis_status: Literal["ok", "failed", "abstained"] = "ok"
    error_message: str | None = None
    media_inspected_ads: list[str] = Field(default_factory=list)
    media_observations: list[dict] = Field(default_factory=list)
    findings: list[ClaimValidationFinding] = Field(default_factory=list)
    rejected_count: int = 0
