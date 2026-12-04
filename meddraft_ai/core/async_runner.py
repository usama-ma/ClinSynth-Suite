"""Bounded asyncio concurrency helpers for ClinSynth-Suite.

Provides configurable ``asyncio.Semaphore``-bounded execution for batch
``EXTRACTION_MODEL`` calls and external scholarly API checks while preserving
deterministic input ordering.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
from typing import Any, Awaitable, Callable, Coroutine, Sequence, TypeVar

from .config import get_config

DEFAULT_MAX_CONCURRENCY = 5

T = TypeVar("T")
R = TypeVar("R")


def resolve_max_concurrency(max_concurrency: int | None = None) -> int:
    """Resolve and clamp the concurrency cap (minimum 1)."""
    if max_concurrency is not None:
        return max(1, int(max_concurrency))
    try:
        cfg_val = int(getattr(get_config(), "LLM_MAX_CONCURRENCY", DEFAULT_MAX_CONCURRENCY))
    except Exception:
        cfg_val = DEFAULT_MAX_CONCURRENCY
    return max(1, cfg_val)


async def run_bounded_async(
    items: Sequence[T],
    worker: Callable[[T], Awaitable[R]],
    *,
    max_concurrency: int | None = None,
    return_exceptions: bool = False,
) -> list[Any]:
    """Execute ``worker(item)`` concurrently under a bounded ``asyncio.Semaphore``.

    Preserves the exact ordering of ``items`` in the returned list.
    """
    if not items:
        return []
    limit = resolve_max_concurrency(max_concurrency)
    semaphore = asyncio.Semaphore(limit)

    async def _guarded(item: T) -> R:
        async with semaphore:
            return await worker(item)

    tasks = [_guarded(item) for item in items]
    return list(await asyncio.gather(*tasks, return_exceptions=return_exceptions))


async def run_bounded_sync_workers(
    items: Sequence[T],
    worker_fn: Callable[[T], R],
    *,
    max_concurrency: int | None = None,
    return_exceptions: bool = False,
) -> list[Any]:
    """Execute a synchronous callable across ``items`` via ``asyncio.to_thread``."""

    async def _thread_worker(item: T) -> R:
        return await asyncio.to_thread(worker_fn, item)

    return await run_bounded_async(
        items,
        _thread_worker,
        max_concurrency=max_concurrency,
        return_exceptions=return_exceptions,
    )


def run_coro_sync(coro: Coroutine[Any, Any, R]) -> R:
    """Execute an async coroutine safely from synchronous code.

    If an event loop is already running in the current thread, runs the
    coroutine in a dedicated background thread so callers never fail with
    ``asyncio.run() cannot be called from a running event loop``.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(asyncio.run, coro)
        return future.result()
