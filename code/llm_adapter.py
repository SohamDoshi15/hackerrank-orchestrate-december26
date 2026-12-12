from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Literal, Protocol

from pydantic import BaseModel

from models import CaseBundle
from nl_schema import (
    ExtractedIncentiveRule,
    ExtractedPerAdContribution,
    ExtractedReservationOption,
    FinancialExtractionResponse,
    LLMCaseInterpretation,
    NLInstructionExtraction,
    SynthesisResponse,
)


# Configurable per-1M-token USD pricing for known Gemini models (input, output).
# If a model is not listed, estimated_cost_usd remains None rather than inventing a value.
GEMINI_PRICING_PER_1M_TOKENS: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-flash-lite": (0.075, 0.30),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
}


def estimate_gemini_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    pricing_table: dict[str, tuple[float, float]] | None = None,
) -> float | None:
    table = pricing_table if pricing_table is not None else GEMINI_PRICING_PER_1M_TOKENS
    rates = table.get(model)
    if rates is None:
        return None
    in_rate, out_rate = rates
    return round((input_tokens / 1_000_000.0) * in_rate + (output_tokens / 1_000_000.0) * out_rate, 6)


class LLMUsageRecord(BaseModel):
    provider: str
    model: str
    case_id: str = ""
    timestamp: str = ""
    calls: int = 1
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int | None = None
    latency_ms: float = 0.0
    retry_count: int = 0
    api_status: Literal["ok", "error"] = "ok"
    error_message: str | None = None
    estimated_cost_usd: float | None = 0.0


class UsageTracker:
    """Tracks model calls, tokens, latency, retries, and estimated cost."""

    def __init__(self) -> None:
        self.records: list[LLMUsageRecord] = []

    def add(self, rec: LLMUsageRecord) -> None:
        self.records.append(rec)

    @property
    def total_calls(self) -> int:
        return sum(r.calls for r in self.records)

    @property
    def successful_calls(self) -> int:
        return sum(1 for r in self.records if r.api_status == "ok")

    @property
    def failed_calls(self) -> int:
        return sum(1 for r in self.records if r.api_status == "error")

    @property
    def total_input_tokens(self) -> int:
        return sum(r.input_tokens for r in self.records)

    @property
    def total_output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.records)

    @property
    def total_tokens(self) -> int:
        return sum(
            r.total_tokens if r.total_tokens is not None else (r.input_tokens + r.output_tokens)
            for r in self.records
        )

    @property
    def total_cost_usd(self) -> float | None:
        if not self.records:
            return 0.0
        known = [r.estimated_cost_usd for r in self.records if r.estimated_cost_usd is not None]
        if not known:
            return None
        return round(sum(known), 6)

    @property
    def average_latency_ms(self) -> float:
        if not self.records:
            return 0.0
        return round(sum(r.latency_ms for r in self.records) / len(self.records), 2)


class LLMAdapter(Protocol):
    """Provider-agnostic interface for single-call structured case interpretation."""

    def interpret_case(self, bundle: CaseBundle) -> tuple[LLMCaseInterpretation, LLMUsageRecord]:
        ...


class MockLLMAdapter:
    """Offline mock adapter for deterministic testing without external API calls."""

    def __init__(
        self,
        canned_responses: dict[str, LLMCaseInterpretation] | None = None,
    ) -> None:
        self.canned_responses = canned_responses or {}

    def interpret_case(self, bundle: CaseBundle) -> tuple[LLMCaseInterpretation, LLMUsageRecord]:
        req = bundle.request
        in_tok = len(req.question.split()) * 2
        out_tok = 64
        usage = LLMUsageRecord(
            provider="mock",
            model="mock-deterministic-v1",
            case_id=req.case_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            calls=1,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            latency_ms=0.5,
            retry_count=0,
            api_status="ok",
            estimated_cost_usd=0.0,
        )
        if req.case_id in self.canned_responses:
            return self.canned_responses[req.case_id], usage

        contribs: list[ExtractedPerAdContribution] = []
        res_opts: list[ExtractedReservationOption] = []
        res_mode = False
        inc_rule: ExtractedIncentiveRule | None = None

        eff_match = re.search(r"effective on (\d{4}-\d{2}-\d{2})", req.question)
        eff_date = eff_match.group(1) if eff_match else None

        for m in re.finditer(r"\$(\d+(?:\.\d+)?)\s+(?:per qualifying unit\s+)?for\s+(ad_\d+)", req.question):
            val = float(m.group(1))
            ad_id = m.group(2)
            contribs.append(
                ExtractedPerAdContribution(
                    value_usd=val,
                    effective_date=eff_date,
                    includes_incentive=True,
                    original_text_evidence=req.question,
                    entity_ref=ad_id,
                    confidence="EXPLICIT",
                )
            )

        for (scope_id, ad_id), lim in bundle.ad_limits.items():
            m_res = re.search(
                r"full \$(\d+(?:\.\d+)?)\s+booking\.\s*Contribution is \$(\d+(?:\.\d+)?)\s+per qualifying order",
                lim.reason,
            )
            if m_res:
                res_mode = True
                res_price = float(m_res.group(1))
                contrib_val = float(m_res.group(2))
                res_opts.append(
                    ExtractedReservationOption(
                        reservation_price_usd=res_price,
                        scope_id=scope_id,
                        original_text_evidence=lim.reason,
                        entity_ref=ad_id,
                        confidence="EXPLICIT",
                    )
                )
                contribs.append(
                    ExtractedPerAdContribution(
                        value_usd=contrib_val,
                        includes_incentive=False,
                        original_text_evidence=lim.reason,
                        entity_ref=ad_id,
                        confidence="EXPLICIT",
                    )
                )

        if "subtract the per-order incentive" in req.question:
            inc_rule = ExtractedIncentiveRule(
                apply_incentive_subtraction=True,
                incentive_cost_usd=req.incentive_cost_usd,
                original_text_evidence="subtract the per-order incentive in this request",
                confidence="EXPLICIT",
            )

        interp = LLMCaseInterpretation(
            nl_extractions=NLInstructionExtraction(
                per_ad_contributions=contribs,
                reservation_mode=res_mode,
                reservation_options=res_opts,
                incentive_rule=inc_rule,
            ),
            rationale="Mock offline interpretation.",
        )
        return interp, usage

    def interpret_case_synthesis(
        self,
        bundle: CaseBundle,
        candidates: list,
        allocations: list,
        unallocated_budget_usd: float,
        creative_summary,
        media_assets: list | None = None,
    ) -> tuple[SynthesisResponse, LLMUsageRecord]:
        req = bundle.request
        usage = LLMUsageRecord(
            provider="mock",
            model="mock-deterministic-v1",
            case_id=req.case_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            calls=1,
            input_tokens=150,
            output_tokens=80,
            total_tokens=230,
            latency_ms=0.5,
            retry_count=0,
            api_status="ok",
            estimated_cost_usd=0.0,
        )
        if req.case_id in self.canned_responses and isinstance(self.canned_responses[req.case_id], SynthesisResponse):
            return self.canned_responses[req.case_id], usage  # type: ignore[return-value]
        return SynthesisResponse(rationale="Mock synthesis."), usage
