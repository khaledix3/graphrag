# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Cached responses are keyed by the configured model and call_args (#2643)."""

from typing import Any, Literal
from unittest.mock import MagicMock

from graphrag_cache.memory_cache import MemoryCache
from graphrag_llm.cache import create_cache_key
from graphrag_llm.config import ModelConfig
from graphrag_llm.middleware import with_middleware_pipeline
from graphrag_llm.types import LLMCompletionResponse, LLMEmbeddingResponse
from graphrag_llm.utils import create_completion_response, create_embedding_response

_MESSAGES = [{"role": "user", "content": "hello"}]


def _cached_model_fn(
    cache: MemoryCache,
    model_config: ModelConfig,
    calls: list[str],
    request_type: Literal["chat", "embedding"] = "chat",
):
    """Wrap a fake base model function in the pipeline, with only the cache on."""

    def _model_fn(**_: Any) -> LLMCompletionResponse | LLMEmbeddingResponse:
        calls.append(model_config.model)
        if request_type == "embedding":
            dimensions = 3 if "small" in model_config.model else 5
            return create_embedding_response([0.1] * dimensions)
        return create_completion_response(f"call {len(calls)}")

    async def _async_model_fn(
        **kwargs: Any,
    ) -> LLMCompletionResponse | LLMEmbeddingResponse:
        return _model_fn(**kwargs)

    _, async_model_fn = with_middleware_pipeline(
        model_config=model_config,
        model_fn=_model_fn,
        async_model_fn=_async_model_fn,
        metrics_processor=None,
        cache=cache,
        cache_key_creator=create_cache_key,
        request_type=request_type,
        tokenizer=MagicMock(),
        rate_limiter=None,
        retrier=None,
    )
    return async_model_fn


def _config(model: str, **call_args: Any) -> ModelConfig:
    return ModelConfig(
        model_provider="openai", model=model, api_key="x", call_args=call_args
    )


async def test_completions_are_cached_per_model_and_call_args() -> None:
    """A new model or call_arg misses the cache; a repeated request still hits."""
    cache = MemoryCache()
    calls: list[str] = []

    contents = []
    for config in [
        _config("gpt-4.1", temperature=0),
        _config("gpt-4o", temperature=0),
        _config("gpt-4o", temperature=1),
        _config("gpt-4o", temperature=1),
    ]:
        response = await _cached_model_fn(cache, config, calls)(messages=_MESSAGES)
        contents.append(response.content)

    assert calls == ["gpt-4.1", "gpt-4o", "gpt-4o"]
    assert contents == ["call 1", "call 2", "call 3", "call 3"]


async def test_embeddings_are_cached_per_model() -> None:
    """Switching embedding models must not return the other model's vectors."""
    cache = MemoryCache()
    calls: list[str] = []

    small_fn = _cached_model_fn(
        cache, _config("text-embedding-3-small"), calls, "embedding"
    )
    large_fn = _cached_model_fn(
        cache, _config("text-embedding-3-large"), calls, "embedding"
    )
    small = await small_fn(input=["hello"])
    large = await large_fn(input=["hello"])

    assert calls == ["text-embedding-3-small", "text-embedding-3-large"]
    assert len(small.first_embedding) == 3
    assert len(large.first_embedding) == 5


async def test_request_argument_overrides_configured_call_arg() -> None:
    """call_args merge under the request kwargs, as the base functions send them."""
    cache = MemoryCache()
    calls: list[str] = []

    first = await _cached_model_fn(cache, _config("gpt-4o", temperature=0), calls)(
        messages=_MESSAGES, temperature=1
    )
    second = await _cached_model_fn(cache, _config("gpt-4o", temperature=1), calls)(
        messages=_MESSAGES
    )

    assert calls == ["gpt-4o"]
    assert second.content == first.content
