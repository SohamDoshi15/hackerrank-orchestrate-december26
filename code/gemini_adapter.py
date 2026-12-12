from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr, ValidationError

from llm_adapter import LLMUsageRecord, estimate_gemini_cost
from models import CaseBundle, CreativeAsset
from nl_schema import FinancialExtractionResponse, LLMCaseInterpretation, SynthesisResponse
from prompt_builder import build_case_prompt, build_financial_prompt, build_synthesis_prompt


ROOT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


class GeminiConfigError(RuntimeError):
    """Raised when required Gemini environment configuration is missing or invalid."""


class GeminiAPIError(RuntimeError):
    """Raised when a Gemini API call fails after bounded retries or returns invalid output."""


class GeminiConfig(BaseModel):
    api_key: SecretStr = Field(..., repr=False)
    model: str = "gemini-3.5-flash-lite"
    temperature: float = 0.0
    max_output_tokens: int = 2048
    timeout_seconds: float = 30.0
    max_retries: int = 2

    @classmethod
    def from_env(cls, env_path: Path | str | None = ROOT_ENV_PATH) -> "GeminiConfig":
        if env_path is not None and Path(env_path).exists():
            load_dotenv(dotenv_path=env_path, override=False)

        raw_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        if not raw_key or raw_key.lower().startswith("your_"):
            raise GeminiConfigError(
                "Missing GEMINI_API_KEY. Set a valid GEMINI_API_KEY in root .env or environment."
            )

        model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
        temperature = float(os.environ.get("GEMINI_TEMPERATURE", "0.0"))
        max_output_tokens = int(os.environ.get("GEMINI_MAX_OUTPUT_TOKENS", "2048"))
        timeout_seconds = float(os.environ.get("GEMINI_TIMEOUT_SECONDS", "30.0"))

        return cls(
            api_key=SecretStr(raw_key),
            model=model,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
        )


def _is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status_code, int) and status_code in {429, 500, 502, 503, 504}:
        return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in ("429", "rate limit", "quota", "timeout", "timed out", "503", "unavailable", "500", "502", "504")
    )


def _redact_secret(text: str, secret: str) -> str:
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


class GeminiAdapter:
    """Provider-isolated Gemini adapter implementing LLMAdapter using official google-genai SDK."""

    def __init__(
        self,
        config: GeminiConfig | None = None,
        client: Any | None = None,
        sleep_fn: Any = time.sleep,
    ) -> None:
        self.config = config if config is not None else GeminiConfig.from_env()
        self._sleep = sleep_fn
        if client is not None:
            self._client = client
        else:
            try:
                from google import genai  # type: ignore[import-untyped]
            except ImportError as exc:
                raise GeminiConfigError(
                    "google-genai SDK is not installed. Run: pip install -r requirements.txt"
                ) from exc
            self._client = genai.Client(api_key=self.config.api_key.get_secret_value())

    def _build_generate_config(self, system_instruction: str, schema_cls: type = LLMCaseInterpretation) -> Any:
        try:
            from google.genai import types  # type: ignore[import-untyped]

            return types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=self.config.temperature,
                max_output_tokens=self.config.max_output_tokens,
                response_mime_type="application/json",
                response_schema=schema_cls,
                http_options=types.HttpOptions(timeout=int(self.config.timeout_seconds * 1000)),
            )
        except ImportError:
            return {
                "system_instruction": system_instruction,
                "temperature": self.config.temperature,
                "max_output_tokens": self.config.max_output_tokens,
                "response_mime_type": "application/json",
                "response_schema": schema_cls,
            }

    def interpret_case(self, bundle: CaseBundle) -> tuple[LLMCaseInterpretation, LLMUsageRecord]:
        system_instruction, user_prompt = build_case_prompt(bundle)
        return self._call_structured(bundle, system_instruction, user_prompt, LLMCaseInterpretation)

    def interpret_case_financial(self, bundle: CaseBundle) -> tuple[FinancialExtractionResponse, LLMUsageRecord]:
        system_instruction, user_prompt = build_financial_prompt(bundle)
        return self._call_structured(bundle, system_instruction, user_prompt, FinancialExtractionResponse)

    def interpret_case_synthesis(
        self,
        bundle: CaseBundle,
        candidates: list,
        allocations: list,
        unallocated_budget_usd: float,
        creative_summary,
        media_assets: list[CreativeAsset] | None = None,
    ) -> tuple[SynthesisResponse, LLMUsageRecord]:
        inspected_ids = [a.ad_id for a in (media_assets or [])]
        system_instruction, user_prompt = build_synthesis_prompt(
            bundle, candidates, allocations, unallocated_budget_usd, creative_summary, inspected_ad_ids=inspected_ids
        )
        contents: Any = user_prompt
        if media_assets:
            try:
                from google.genai import types  # type: ignore[import-untyped]

                parts: list[Any] = [user_prompt]
                for asset in media_assets:
                    mime = "image/jpeg" if asset.media_type == "image" else "video/mp4"
                    with open(asset.resolved_path, "rb") as f:
                        parts.append(types.Part.from_bytes(data=f.read(), mime_type=mime))
                contents = parts
            except ImportError:
                contents = user_prompt
        return self._call_structured(bundle, system_instruction, contents, SynthesisResponse)

    def _call_structured(
        self,
        bundle: CaseBundle,
        system_instruction: str,
        user_prompt: str,
        schema_cls: type,
    ) -> tuple[Any, LLMUsageRecord]:
        case_id = bundle.request.case_id
        gen_config = self._build_generate_config(system_instruction, schema_cls=schema_cls)
        secret = self.config.api_key.get_secret_value()

        last_exc: Exception | None = None
        retries = 0
        start = time.perf_counter()

        for attempt in range(self.config.max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.config.model,
                    contents=user_prompt,
                    config=gen_config,
                )
                latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

                usage_meta = getattr(response, "usage_metadata", None)
                in_tok = int(getattr(usage_meta, "prompt_token_count", 0) or 0)
                out_tok = int(getattr(usage_meta, "candidates_token_count", 0) or 0)
                tot_tok = getattr(usage_meta, "total_token_count", None)
                tot_tok_int = int(tot_tok) if tot_tok is not None else (in_tok + out_tok)

                raw_text = getattr(response, "text", None)
                if not raw_text or not isinstance(raw_text, str):
                    raise GeminiAPIError(f"Empty or non-text Gemini response for {case_id}")

                try:
                    parsed = schema_cls.model_validate_json(raw_text)
                except ValidationError as ve:
                    raise GeminiAPIError(f"Malformed/invalid schema from Gemini for {case_id}: {ve}") from ve

                usage = LLMUsageRecord(
                    provider="gemini",
                    model=self.config.model,
                    case_id=case_id,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    calls=attempt + 1,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    total_tokens=tot_tok_int,
                    latency_ms=latency_ms,
                    retry_count=retries,
                    api_status="ok",
                    estimated_cost_usd=estimate_gemini_cost(self.config.model, in_tok, out_tok),
                )
                return parsed, usage

            except GeminiAPIError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < self.config.max_retries and _is_transient_error(exc):
                    retries += 1
                    self._sleep(min(2.0 ** attempt, 4.0))
                    continue
                break

        safe_msg = _redact_secret(str(last_exc) if last_exc else "Unknown Gemini error", secret)
        raise GeminiAPIError(f"Gemini API failed for {case_id} after {retries} retries: {safe_msg}")
