"""OpenAI compatible chat completions client.

This module contains ONLY a real HTTP client for an OpenAI compatible
chat completions endpoint. There are no mock providers, no scripted
responses, and no fake models anywhere in the product. A live run needs
a real API key and base URL, supplied through environment variables
(see ``.env.example``). Point the base URL at Crestline's sandbox API
once credentials are provided.

Rate limiting uses a token bucket (calls per minute) plus an asyncio
semaphore (concurrent calls). Retries cover 429 and 5xx responses with
exponential backoff and honor the retry after header when present.
"""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass, field

import httpx

from .errors import ConfigurationError, ProviderError, RateLimitError

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_RATE_LIMIT_PER_MINUTE = 60
DEFAULT_MAX_CONCURRENCY = 4


@dataclass
class ProviderConfig:
    """Configuration for one OpenAI compatible endpoint."""

    base_url: str
    api_key: str
    model: str
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_retries: int = DEFAULT_MAX_RETRIES
    rate_limit_per_minute: int = DEFAULT_RATE_LIMIT_PER_MINUTE
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY


@dataclass
class ProviderResponse:
    """A completed chat completion call."""

    text: str
    model: str
    usage: dict
    latency_ms: int
    raw: dict = field(default_factory=dict)


def config_from_env() -> ProviderConfig:
    """Build a provider config from environment variables only.

    Required: EVAL_PROVIDER_API_KEY. Optional: EVAL_PROVIDER_BASE_URL,
    EVAL_PROVIDER_MODEL, EVAL_PROVIDER_TIMEOUT, EVAL_PROVIDER_MAX_RETRIES,
    EVAL_PROVIDER_RATE_LIMIT_PER_MINUTE, EVAL_PROVIDER_MAX_CONCURRENCY.
    """
    api_key = os.environ.get("EVAL_PROVIDER_API_KEY", "").strip()
    if not api_key:
        raise ConfigurationError(
            "EVAL_PROVIDER_API_KEY is not set. Live runs need a real API "
            "key; see .env.example for the full list of variables."
        )
    return ProviderConfig(
        base_url=os.environ.get("EVAL_PROVIDER_BASE_URL", DEFAULT_BASE_URL).rstrip("/"),
        api_key=api_key,
        model=os.environ.get("EVAL_PROVIDER_MODEL", DEFAULT_MODEL),
        timeout_s=float(os.environ.get("EVAL_PROVIDER_TIMEOUT", DEFAULT_TIMEOUT_S)),
        max_retries=int(os.environ.get("EVAL_PROVIDER_MAX_RETRIES", DEFAULT_MAX_RETRIES)),
        rate_limit_per_minute=int(
            os.environ.get(
                "EVAL_PROVIDER_RATE_LIMIT_PER_MINUTE", DEFAULT_RATE_LIMIT_PER_MINUTE
            )
        ),
        max_concurrency=int(
            os.environ.get("EVAL_PROVIDER_MAX_CONCURRENCY", DEFAULT_MAX_CONCURRENCY)
        ),
    )


class _TokenBucket:
    """A simple async token bucket limiting calls per minute."""

    def __init__(self, rate_per_minute: int) -> None:
        self.capacity = max(1, rate_per_minute)
        self.tokens = float(self.capacity)
        self.refill_per_second = self.capacity / 60.0
        self.updated_at = time.monotonic()
        self.lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Wait until one token is available, then take it."""
        while True:
            async with self.lock:
                now = time.monotonic()
                elapsed = now - self.updated_at
                self.tokens = min(
                    float(self.capacity),
                    self.tokens + elapsed * self.refill_per_second,
                )
                self.updated_at = now
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return
                wait = (1.0 - self.tokens) / self.refill_per_second
            await asyncio.sleep(wait)


class ProviderClient:
    """A real OpenAI compatible chat completions client."""

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config
        self._bucket = _TokenBucket(config.rate_limit_per_minute)
        self._semaphore = asyncio.Semaphore(max(1, config.max_concurrency))
        self._client: httpx.AsyncClient | None = None
        self.calls_made = 0
        self.retries_made = 0

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            # trust_env=False keeps ambient proxy variables out of the
            # client. The platform talks to one explicit base URL, and a
            # proxy from the shell would route requests elsewhere.
            self._client = httpx.AsyncClient(
                timeout=self.config.timeout_s, trust_env=False
            )
        return self._client

    async def aclose(self) -> None:
        """Close the underlying HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def complete(
        self,
        messages: list[dict],
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> ProviderResponse:
        """Send one chat completion request, with retries.

        Retries apply to 429 and 5xx responses. A 4xx other than 429 is
        returned as an error at once, because retrying will not help.
        A timeout raises ProviderError with kind "timeout"; a connection
        failure raises ProviderError with kind "connection".
        """
        url = f"{self.config.base_url}/chat/completions"
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "content-type": "application/json",
        }
        await self._bucket.acquire()
        async with self._semaphore:
            client = await self._get_client()
            last_error: Exception | None = None
            for attempt in range(self.config.max_retries + 1):
                started = time.monotonic()
                try:
                    response = await client.post(url, json=payload, headers=headers)
                except httpx.TimeoutException as exc:
                    raise ProviderError(
                        f"Provider request timed out after {self.config.timeout_s}s.",
                        kind="timeout",
                    ) from exc
                except httpx.RequestError as exc:
                    raise ProviderError(
                        f"Could not reach the provider at {self.config.base_url}: {exc}.",
                        kind="connection",
                    ) from exc
                latency_ms = int((time.monotonic() - started) * 1000)
                if response.status_code == 200:
                    self.calls_made += 1
                    return self._parse_success(response.json(), latency_ms)
                if response.status_code == 429:
                    self.retries_made += 1
                    if attempt == self.config.max_retries:
                        raise RateLimitError(
                            "Provider rate limit hit and retries exhausted.",
                            {"status": 429, "body": response.text[:500]},
                        )
                    await asyncio.sleep(self._backoff_seconds(attempt, response))
                    continue
                if 500 <= response.status_code < 600:
                    self.retries_made += 1
                    last_error = ProviderError(
                        f"Provider returned HTTP {response.status_code}.",
                        kind="server",
                        detail={"status": response.status_code},
                    )
                    if attempt == self.config.max_retries:
                        raise last_error
                    await asyncio.sleep(self._backoff_seconds(attempt, response))
                    continue
                raise ProviderError(
                    f"Provider returned HTTP {response.status_code}: "
                    f"{response.text[:500]}",
                    kind="client",
                    detail={"status": response.status_code},
                )
            raise last_error or ProviderError("Provider call failed.", kind="server")

    @staticmethod
    def _backoff_seconds(attempt: int, response: httpx.Response) -> float:
        """Backoff for a retry, honoring retry after when present."""
        retry_after = response.headers.get("retry-after")
        if retry_after:
            try:
                return max(0.0, float(retry_after))
            except ValueError:
                pass
        return min(2.0 ** attempt, 30.0)

    @staticmethod
    def _parse_success(body: dict, latency_ms: int) -> ProviderResponse:
        """Parse an OpenAI shaped chat completion body."""
        try:
            choice = body["choices"][0]
            text = choice["message"]["content"] or ""
            model = body.get("model", "")
            usage = body.get("usage", {}) or {}
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                "Provider returned a body that is not an OpenAI shaped "
                "chat completion response.",
                kind="server",
            ) from exc
        return ProviderResponse(
            text=text, model=model, usage=usage, latency_ms=latency_ms, raw=body
        )
