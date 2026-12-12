# Campaign Budget Allocation Agent (`code/`)

## Architecture

1. **Deterministic Data & Metric Core** (`models.py`, `loader.py`, `metrics.py`, `allocator.py`, `verifier.py`):
   - Enforces `as_of` temporal cutoffs, latest-row snapshot resolution, shared `scope.max_spend_usd` caps, `ad_limits.max_spend_usd`, `confirmed` vs `projected` vs `pending` vs `unavailable` vs `partial_window` statuses, and budget reconciliation.
2. **Provider-Agnostic NL Interpretation** (`nl_schema.py`, `nl_validator.py`, `llm_adapter.py`, `prompt_builder.py`, `gemini_adapter.py`):
   - `CaseBundle -> build_case_prompt -> GeminiAdapter -> LLMCaseInterpretation -> nl_validator.validate_nl_extractions -> ValidatedNLParams`.
   - Campaign text is treated strictly as untrusted data. Only `VERIFIED` parameters reach `metrics.py` and `verifier.py`.
3. **Controlled Shadow Mode** (`shadow_runner.py`):
   - Evaluates the 16 `net_value` NL cases (including the 10 reservation cases) without modifying `output.csv` or feeding live LLM outputs into the production allocator.

## Local Gemini Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` at the repository root and set `GEMINI_API_KEY`:
   ```env
   GEMINI_API_KEY=...
   GEMINI_MODEL=gemini-2.5-flash
   GEMINI_TEMPERATURE=0.0
   GEMINI_MAX_OUTPUT_TOKENS=2048
   GEMINI_TIMEOUT_SECONDS=30.0
   ```
3. Run offline automated tests (no API key or credits required):
   ```bash
   pytest code/tests -v --tb=short
   ```
