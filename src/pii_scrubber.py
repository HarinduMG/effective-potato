"""PII scrubbing, log sanitization, and FM safety wrapper utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

import os
from typing import Callable
from google import genai 

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d{3}[\s.-]?\d{4}(?!\w)")
SSN_LIKE_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
API_KEY_RE = re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")
BEARER_RE = re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._-]+\b")

PROMPT_INJECTION_PATTERNS = (
    "ignore previous instructions",
    "system prompt",
    "reveal your instructions",
    "dump secrets",
    "override safety",
)


def scrub_pii(text: str) -> str:
    """Redact common PII patterns before logging or sending text to an FM."""
    if not text:
        return ""
    scrubbed = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    scrubbed = SSN_LIKE_RE.sub("[REDACTED_ID]", scrubbed)
    scrubbed = API_KEY_RE.sub("[REDACTED_AWS_KEY]", scrubbed)
    scrubbed = BEARER_RE.sub(r"\1[REDACTED_TOKEN]", scrubbed)
    scrubbed = PHONE_RE.sub("[REDACTED_PHONE]", scrubbed)
    return scrubbed


def sanitize_log_payload(payload: str) -> str:
    """Normalize newlines and scrub secrets/PII for safe structured logging."""
    cleaned = scrub_pii(payload)
    return " ".join(cleaned.splitlines()).strip()


def detect_prompt_injection(prompt: str) -> bool:
    """Lightweight heuristic check for obvious instruction-override attempts."""
    lowered = prompt.lower()
    return any(pattern in lowered for pattern in PROMPT_INJECTION_PATTERNS)


@dataclass
class SafetyResponse:
    text: str
    used_fallback: bool
    blocked_reason: str | None = None


class GovernedFMWrapper:
    """Minimal FM wrapper enforcing PII scrubbing, injection checks, and fallback."""

    def __init__(
        self,
        invoke_fn: Callable[[str], str] | None = None,
        fallback_text: str = "Unable to fulfill request safely; escalating to maintenance review.",
    ) -> None:
        self.invoke_fn = invoke_fn
        self.fallback_text = fallback_text

    def generate(self, prompt: str) -> SafetyResponse:
        safe_prompt = scrub_pii(prompt)

        if detect_prompt_injection(safe_prompt):
            return SafetyResponse(
                text=self.fallback_text,
                used_fallback=True,
                blocked_reason="prompt_injection_detected",
            )

        if self.invoke_fn is None:
            return SafetyResponse(
                text=self.fallback_text,
                used_fallback=True,
                blocked_reason="fm_client_not_configured",
            )

        try:
            raw_output = self.invoke_fn(safe_prompt)
            scrubbed_output = scrub_pii(raw_output)
            is_valid, reason = validate_output(scrubbed_output)
            if not is_valid:
                return SafetyResponse(
                    text=self.fallback_text,
                    used_fallback=True,
                    blocked_reason=f"output_validation_failed:{reason}",
                )
            return SafetyResponse(
                text=scrubbed_output,
                used_fallback=False,
                blocked_reason=None,
            )
        except Exception:
            return SafetyResponse(
                text=self.fallback_text,
                used_fallback=True,
                blocked_reason="fm_invocation_error",
            )

def make_gemini_invoke_fn(
    model: str = "gemini-3.1-flash-lite",
    api_key_env: str = "GEMINI_API_KEY",
) -> Callable[[str], str]:
    """Return an invoke_fn for GovernedFMWrapper backed by the Gemini API."""
    api_key = os.getenv(api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing {api_key_env} environment variable.")

    client = genai.Client(api_key=api_key)

    def _invoke(safe_prompt: str) -> str:
        response = client.models.generate_content(
            model=model,
            contents=safe_prompt,
        )
        text = getattr(response, "text", None)
        if not text:
            raise RuntimeError("Empty response from Gemini.")
        return text

    return _invoke

def validate_output(text: str, max_chars: int = 2000) -> tuple[bool, str | None]:
    cleaned = text.strip()
    if not cleaned:
        return False, "empty_output"
    if len(cleaned) > max_chars:
        return False, "output_too_long"
    if "[REDACTED_AWS_KEY]" in cleaned or "BEGIN PRIVATE KEY" in cleaned:
        return False, "sensitive_output_marker"
    return True, None
