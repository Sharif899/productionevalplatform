"""Provider client against the local stub server."""

import asyncio

import pytest

from eval_platform.errors import ConfigurationError, ProviderError
from eval_platform.providers import ProviderClient, config_from_env

from .conftest import make_client, openai_chat_response


def run(coro):
    """Run one coroutine to completion in a sync test."""
    return asyncio.run(coro)


def test_success_parses_text_usage_and_model(stub_server):
    base_url, state = stub_server
    state.queue_text("Recorded reply here.", 0.0)

    async def exercise():
        client = make_client(base_url)
        reply = await client.complete([{"role": "user", "content": "Hello"}])
        await client.aclose()
        return reply

    reply = run(exercise())
    assert reply.text == "Recorded reply here."
    assert reply.model == "stub-model"
    assert reply.usage["total_tokens"] == 42
    assert reply.latency_ms >= 0
    assert len(state.requests) == 1
    assert state.requests[0]["model"] == "stub-model"
    assert state.requests[0]["messages"][0]["content"] == "Hello"


def test_429_then_success_retries(stub_server):
    base_url, state = stub_server
    state.queue(429, {"error": {"message": "slow down"}})
    state.queue_text("After rate limit.")

    async def exercise():
        client = make_client(base_url, max_retries=3)
        reply = await client.complete([{"role": "user", "content": "Hi"}])
        retries = client.retries_made
        await client.aclose()
        return reply, retries

    reply, retries = run(exercise())
    assert reply.text == "After rate limit."
    assert retries == 1


def test_500_then_success_retries(stub_server):
    base_url, state = stub_server
    state.queue(500, {"error": {"message": "server broke"}})
    state.queue(500, {"error": {"message": "server broke again"}})
    state.queue_text("Third try worked.")

    async def exercise():
        client = make_client(base_url, max_retries=3)
        reply = await client.complete([{"role": "user", "content": "Hi"}])
        retries = client.retries_made
        await client.aclose()
        return reply, retries

    reply, retries = run(exercise())
    assert reply.text == "Third try worked."
    assert retries == 2


def test_500_exhausted_raises_provider_error(stub_server):
    base_url, state = stub_server
    for _ in range(4):
        state.queue(500, {"error": {"message": "down"}})

    async def exercise():
        client = make_client(base_url, max_retries=3)
        try:
            await client.complete([{"role": "user", "content": "Hi"}])
        finally:
            await client.aclose()

    with pytest.raises(ProviderError) as excinfo:
        run(exercise())
    assert excinfo.value.kind == "server"


def test_400_raises_without_retry(stub_server):
    base_url, state = stub_server
    state.queue(400, {"error": {"message": "bad request"}})

    async def exercise():
        client = make_client(base_url, max_retries=3)
        try:
            await client.complete([{"role": "user", "content": "Hi"}])
        finally:
            await client.aclose()

    with pytest.raises(ProviderError) as excinfo:
        run(exercise())
    assert excinfo.value.kind == "client"


def test_timeout_raises_provider_error(stub_server):
    base_url, state = stub_server
    state.queue_text("Too slow.", delay=2.0)

    async def exercise():
        client = make_client(base_url, timeout_s=0.2, max_retries=0)
        try:
            await client.complete([{"role": "user", "content": "Hi"}])
        finally:
            await client.aclose()

    with pytest.raises(ProviderError) as excinfo:
        run(exercise())
    assert excinfo.value.kind == "timeout"


def test_malformed_body_raises_provider_error(stub_server):
    base_url, state = stub_server
    state.queue(200, {"not": "a completion"})

    async def exercise():
        client = make_client(base_url)
        try:
            await client.complete([{"role": "user", "content": "Hi"}])
        finally:
            await client.aclose()

    with pytest.raises(ProviderError):
        run(exercise())


def test_missing_api_key_raises_configuration_error(monkeypatch):
    monkeypatch.delenv("EVAL_PROVIDER_API_KEY", raising=False)
    with pytest.raises(ConfigurationError):
        config_from_env()


def test_config_from_env_reads_values(monkeypatch):
    monkeypatch.setenv("EVAL_PROVIDER_API_KEY", "env-key")
    monkeypatch.setenv("EVAL_PROVIDER_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("EVAL_PROVIDER_MODEL", "some-model")
    config = config_from_env()
    assert config.api_key == "env-key"
    assert config.base_url == "https://example.com/v1"
    assert config.model == "some-model"
