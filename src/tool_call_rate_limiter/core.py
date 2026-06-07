"""Token-bucket rate limiter for AI agent tool calls.

:class:`RateLimiter` is a single-bucket token-bucket limiter.  Tokens refill
continuously at *rate* tokens per second up to *capacity*.  Each
:meth:`~RateLimiter.acquire`
call consumes one token; when the bucket is empty the call either blocks
(``blocking=True``) or raises :class:`RateLimitExceededError`.

:class:`ToolRateLimiter` wraps a registry of :class:`RateLimiter` instances
keyed by tool name, plus an optional global limiter that gates every call
regardless of which tool is invoked.
"""

from __future__ import annotations

import functools
import time
from typing import Any, Callable


class RateLimitExceededError(RuntimeError):
    """Raised when a non-blocking acquire finds the bucket empty.

    Attributes:
        tool_name: The tool that triggered the limit, or ``None`` for
            a global limiter.
        retry_after: Approximate seconds until one token is available.
    """

    def __init__(
        self,
        tool_name: str | None,
        retry_after: float,
    ) -> None:
        self.tool_name = tool_name
        self.retry_after = retry_after
        scope = f"tool {tool_name!r}" if tool_name else "global"
        super().__init__(
            f"Rate limit exceeded for {scope}; retry after {retry_after:.3f}s"
        )


class RateLimiter:
    """A single token-bucket rate limiter.

    Args:
        rate: Tokens added per second.
        capacity: Maximum tokens in the bucket (burst size).
            Defaults to *rate* (one second of burst).
        clock: Callable that returns the current time in seconds.
            Defaults to :func:`time.monotonic`.

    Example::

        limiter = RateLimiter(rate=10)          # 10 calls/s, burst=10
        limiter.acquire()                        # OK
        limiter.acquire(blocking=True)           # waits if needed
    """

    def __init__(
        self,
        rate: float,
        capacity: float | None = None,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if rate <= 0:
            raise ValueError(f"rate must be > 0, got {rate!r}")
        self._rate = rate
        self._capacity = float(capacity if capacity is not None else rate)
        if self._capacity <= 0:
            raise ValueError(f"capacity must be > 0, got {self._capacity!r}")
        self._clock: Callable[[], float] = (
            clock if clock is not None else time.monotonic
        )
        self._tokens: float = self._capacity
        self._last_refill: float = self._clock()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _refill(self) -> None:
        now = self._clock()
        elapsed = now - self._last_refill
        self._tokens = min(
            self._capacity,
            self._tokens + elapsed * self._rate,
        )
        self._last_refill = now

    def _seconds_until_token(self) -> float:
        """Seconds until at least one token is available."""
        if self._tokens >= 1.0:
            return 0.0
        return (1.0 - self._tokens) / self._rate

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def rate(self) -> float:
        """Tokens added per second."""
        return self._rate

    @property
    def capacity(self) -> float:
        """Maximum bucket size."""
        return self._capacity

    def available_tokens(self) -> float:
        """Current token count after a refill."""
        self._refill()
        return self._tokens

    def acquire(
        self,
        *,
        blocking: bool = False,
        tool_name: str | None = None,
    ) -> None:
        """Consume one token.

        Args:
            blocking: If ``True``, sleep until a token is available.
                If ``False`` (default), raise :class:`RateLimitExceededError`
                instead of sleeping.
            tool_name: Passed through to :class:`RateLimitExceededError`
                for context.

        Raises:
            RateLimitExceededError: When *blocking* is ``False`` and no
                token is available.
        """
        self._refill()
        if self._tokens >= 1.0:
            self._tokens -= 1.0
            return
        wait = self._seconds_until_token()
        if blocking:
            time.sleep(wait)
            self._refill()
            self._tokens -= 1.0
        else:
            raise RateLimitExceededError(tool_name=tool_name, retry_after=wait)

    def try_acquire(self) -> bool:
        """Attempt to consume one token without raising.

        Returns:
            ``True`` if a token was consumed, ``False`` if the bucket
            was empty.
        """
        self._refill()
        if self._tokens >= 1.0:
            self._tokens -= 1.0
            return True
        return False

    def reset(self) -> None:
        """Refill the bucket to capacity and reset the refill timer."""
        self._tokens = self._capacity
        self._last_refill = self._clock()

    def __repr__(self) -> str:
        return (
            f"RateLimiter(rate={self._rate}, capacity={self._capacity},"
            f" tokens={self._tokens:.2f})"
        )


class ToolRateLimiter:
    """Per-tool (and optional global) rate limiter for agent tool calls.

    Args:
        global_limiter: A :class:`RateLimiter` that gates *all* tool calls
            before the per-tool limiter is checked.  ``None`` means no
            global limit.

    Example::

        limiter = ToolRateLimiter()
        limiter.add("search", rate=5)       # 5 calls/s for search
        limiter.add("fetch", rate=2)        # 2 calls/s for fetch
        limiter.acquire("search")           # OK
    """

    def __init__(
        self,
        *,
        global_limiter: RateLimiter | None = None,
    ) -> None:
        self._global = global_limiter
        self._limiters: dict[str, RateLimiter] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def add(
        self,
        tool_name: str,
        rate: float,
        capacity: float | None = None,
        *,
        clock: Callable[[], float] | None = None,
    ) -> RateLimiter:
        """Register a per-tool limiter and return it.

        Args:
            tool_name: Tool identifier.
            rate: Tokens per second.
            capacity: Burst size.  Defaults to *rate*.
            clock: Custom clock; defaults to :func:`time.monotonic`.

        Returns:
            The new :class:`RateLimiter`.
        """
        limiter = RateLimiter(rate=rate, capacity=capacity, clock=clock)
        self._limiters[tool_name] = limiter
        return limiter

    def register(self, tool_name: str, limiter: RateLimiter) -> None:
        """Register an existing :class:`RateLimiter` for *tool_name*."""
        self._limiters[tool_name] = limiter

    def remove(self, tool_name: str) -> None:
        """Remove the limiter for *tool_name*.

        Raises:
            KeyError: If *tool_name* is not registered.
        """
        if tool_name not in self._limiters:
            raise KeyError(f"No rate limiter registered for {tool_name!r}.")
        del self._limiters[tool_name]

    def has_limiter(self, tool_name: str) -> bool:
        """Return ``True`` if a per-tool limiter exists for *tool_name*."""
        return tool_name in self._limiters

    def limiter_for(self, tool_name: str) -> RateLimiter:
        """Return the :class:`RateLimiter` for *tool_name*.

        Raises:
            KeyError: If *tool_name* is not registered.
        """
        if tool_name not in self._limiters:
            raise KeyError(f"No rate limiter registered for {tool_name!r}.")
        return self._limiters[tool_name]

    def tool_names(self) -> list[str]:
        """Sorted list of registered tool names."""
        return sorted(self._limiters)

    # ------------------------------------------------------------------
    # Acquire
    # ------------------------------------------------------------------

    def acquire(
        self,
        tool_name: str,
        *,
        blocking: bool = False,
    ) -> None:
        """Acquire permission to call *tool_name*.

        Checks the global limiter first (if set), then the per-tool limiter
        (if registered).  Tools with no per-tool limiter pass through freely
        (subject only to the global limiter).

        Args:
            tool_name: The tool about to be called.
            blocking: Passed to each underlying :meth:`RateLimiter.acquire`.

        Raises:
            RateLimitExceededError: When any limiter is exhausted and
                *blocking* is ``False``.
        """
        if self._global is not None:
            self._global.acquire(blocking=blocking, tool_name=None)
        if tool_name in self._limiters:
            self._limiters[tool_name].acquire(blocking=blocking, tool_name=tool_name)

    def try_acquire(self, tool_name: str) -> bool:
        """Non-raising acquire.  Returns ``False`` if any limit is exceeded."""
        if self._global is not None and not self._global.try_acquire():
            return False
        if tool_name in self._limiters:
            return self._limiters[tool_name].try_acquire()
        return True

    # ------------------------------------------------------------------
    # Wrap
    # ------------------------------------------------------------------

    def wrap(self, tool_name: str) -> Callable[[Any], Any]:
        """Decorator that wraps a tool function with rate limiting.

        Example::

            @limiter.wrap("search")
            def search(**kwargs):
                ...
        """

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            @functools.wraps(fn)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                self.acquire(tool_name)
                return fn(*args, **kwargs)

            return wrapper

        return decorator

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self, tool_name: str | None = None) -> None:
        """Reset one or all limiters.

        Args:
            tool_name: If given, reset only that limiter.  If ``None``,
                reset the global limiter and all per-tool limiters.
        """
        if tool_name is not None:
            if tool_name not in self._limiters:
                raise KeyError(f"No rate limiter registered for {tool_name!r}.")
            self._limiters[tool_name].reset()
        else:
            if self._global is not None:
                self._global.reset()
            for lim in self._limiters.values():
                lim.reset()

    def __len__(self) -> int:
        return len(self._limiters)

    def __repr__(self) -> str:
        return f"ToolRateLimiter(tools={self.tool_names()!r}, global={self._global!r})"
