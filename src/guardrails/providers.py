import logging
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any


class LLMProvider(ABC):
    """Abstract contract for LLM inference providers."""

    @abstractmethod
    def complete(self, prompt: str, **kwargs: Any) -> str:
        """Generates a completion string from the model given a prompt."""
        ...


class FakeProvider(LLMProvider):
    """Deterministic provider for testing and reproducible unit tests.
    Returns scripted responses in FIFO order and records prompt history."""

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.history: list[str] = []
        self.call_count: int = 0

    def complete(self, prompt: str, **kwargs: Any) -> str:
        self.history.append(prompt)
        self.call_count += 1
        if not self.responses:
            raise RuntimeError(
                f"FakeProvider ran out of scripted responses after {self.call_count - 1} calls"
            )
        return self.responses.pop(0)


# ---------------------------------------------------------------------------
# Gemini (google-genai SDK). Optional: pip install -e '.[llm]'
# ---------------------------------------------------------------------------

# Tried in order. The first is the cheapest/fastest; the rest are fallbacks used only when a
# model is rate-limited (429), overloaded (503) or otherwise unavailable.
DEFAULT_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
)

# 429 = quota / rate limit for THIS model -> move to the next model straight away.
# 5xx = transient server trouble -> one short retry on the same model, then move on.
_RATE_LIMITED = {429}
_TRANSIENT_SERVER = {500, 502, 503, 504}
# 404 = model not available for this key / retired -> next model
_MODEL_UNAVAILABLE = {404}
_TRANSPORT_ERRORS = {
    "TimeoutException", "TransportError", "TimeoutError", "ConnectionError", "ReadTimeout",
}

_log = logging.getLogger(__name__)


class ProviderError(RuntimeError):
    """Raised by a provider after every model / retry failed. Never carries the prompt or key."""


def _status_code(exc: Exception) -> int | None:
    code = getattr(exc, "code", None)
    if isinstance(code, int) and not isinstance(code, bool):
        return code
    return None


def _is_transport_error(exc: Exception) -> bool:
    return any(k.__name__ in _TRANSPORT_ERRORS for k in type(exc).__mro__)


class GeminiProvider(LLMProvider):
    """LLMProvider backed by Google Gemini via the google-genai SDK.

    - Models are tried in order; 429 / 503 / 404 / timeouts fall back to the next model.
    - 5xx and timeouts get `retries_per_model` short retries (exponential backoff) first.
    - The API key comes from `api_key` or env GEMINI_API_KEY. It is handed to the SDK
      client and never stored on this object, logged, or put in an exception message.
    - Logs carry only model name, status code and attempt number, never prompt text.
    - `client` injects a pre-built (or mocked) genai.Client; no network needed in tests.
    """

    def __init__(
        self,
        api_key: str | None = None,
        models: Sequence[str] = DEFAULT_GEMINI_MODELS,
        timeout_s: float = 20.0,
        retries_per_model: int = 1,
        backoff_s: float = 0.5,
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
        system_instruction: str | None = None,
        client: Any = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not models:
            raise ValueError("GeminiProvider needs at least one model name")
        self.models = list(models)
        self.timeout_s = timeout_s
        self.retries_per_model = max(0, retries_per_model)
        self.backoff_s = max(0.0, backoff_s)
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.system_instruction = system_instruction
        self._sleep = sleep
        self.last_model: str | None = None
        self.call_count: int = 0
        self._client = client if client is not None else self.make_client(api_key, timeout_s)

    @staticmethod
    def make_client(api_key: str | None = None, timeout_s: float = 20.0) -> Any:
        """Builds a genai.Client (shareable across providers / threads)."""
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY is not set (pass api_key=... or set the env var)")
        try:
            from google import genai
            from google.genai import types
        except ImportError as e:
            raise ImportError(
                "GeminiProvider requires google-genai (pip install -e '.[llm]')"
            ) from e
        return genai.Client(
            api_key=key,
            http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),  # milliseconds
        )

    def __repr__(self) -> str:  # never show the key / client internals
        return f"GeminiProvider(models={self.models!r}, timeout_s={self.timeout_s})"

    def _config(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        config: dict[str, Any] = {
            "temperature": kwargs.get("temperature", self.temperature),
            "max_output_tokens": kwargs.get("max_output_tokens", self.max_output_tokens),
        }
        system = kwargs.get("system_instruction", self.system_instruction)
        if system:
            config["system_instruction"] = system
        if kwargs.get("response_mime_type"):
            config["response_mime_type"] = kwargs["response_mime_type"]
        return config

    def complete(self, prompt: str, **kwargs: Any) -> str:
        config = self._config(kwargs)
        self.call_count += 1
        last_failure = "no attempt made"

        for model in self.models:
            for attempt in range(self.retries_per_model + 1):
                try:
                    response = self._client.models.generate_content(
                        model=model, contents=prompt, config=config
                    )
                except Exception as exc:
                    code = _status_code(exc)
                    last_failure = f"{model}: {type(exc).__name__}" + (f" {code}" if code else "")
                    _log.warning("gemini call failed model=%s status=%s attempt=%d",
                                 model, code if code else type(exc).__name__, attempt + 1)
                    if code in _RATE_LIMITED or code in _MODEL_UNAVAILABLE:
                        break  # next model
                    if code in _TRANSIENT_SERVER or _is_transport_error(exc):
                        if attempt < self.retries_per_model:
                            self._sleep(self.backoff_s * (2 ** attempt))
                            continue
                        break  # retries used up -> next model
                    # 400 / 401 / 403 etc: the next model will fail the same way
                    raise ProviderError(f"gemini request failed: {last_failure}") from None

                text = getattr(response, "text", None)
                if not text or not str(text).strip():
                    # safety-filtered or empty candidate: another model may answer
                    last_failure = f"{model}: empty response"
                    _log.warning("gemini empty response model=%s", model)
                    break
                self.last_model = model
                return str(text)

        raise ProviderError(f"all Gemini models failed (last: {last_failure})")
