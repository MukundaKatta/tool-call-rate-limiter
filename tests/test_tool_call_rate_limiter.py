"""Tests for tool-call-rate-limiter."""

from __future__ import annotations

import pytest

from tool_call_rate_limiter import RateLimiter, RateLimitExceededError, ToolRateLimiter

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_clock(start: float = 0.0):
    """Return (clock, advance) pair backed by a mutable list."""
    t = [start]

    def clock() -> float:
        return t[0]

    def advance(seconds: float) -> None:
        t[0] += seconds

    return clock, advance


# ---------------------------------------------------------------------------
# RateLimitExceededError
# ---------------------------------------------------------------------------


def test_error_attributes():
    err = RateLimitExceededError(tool_name="search", retry_after=0.5)
    assert err.tool_name == "search"
    assert err.retry_after == pytest.approx(0.5)


def test_error_global_scope():
    err = RateLimitExceededError(tool_name=None, retry_after=0.1)
    assert "global" in str(err)


def test_error_tool_scope():
    err = RateLimitExceededError(tool_name="fetch", retry_after=0.2)
    assert "fetch" in str(err)


# ---------------------------------------------------------------------------
# RateLimiter — construction
# ---------------------------------------------------------------------------


def test_rate_limiter_default_capacity():
    lim = RateLimiter(rate=5)
    assert lim.capacity == pytest.approx(5)


def test_rate_limiter_explicit_capacity():
    lim = RateLimiter(rate=5, capacity=10)
    assert lim.capacity == pytest.approx(10)


def test_rate_limiter_invalid_rate():
    with pytest.raises(ValueError):
        RateLimiter(rate=0)


def test_rate_limiter_negative_rate():
    with pytest.raises(ValueError):
        RateLimiter(rate=-1)


def test_rate_limiter_invalid_capacity():
    with pytest.raises(ValueError):
        RateLimiter(rate=5, capacity=0)


def test_rate_limiter_repr():
    lim = RateLimiter(rate=2)
    assert "RateLimiter" in repr(lim)


# ---------------------------------------------------------------------------
# RateLimiter — acquire (non-blocking)
# ---------------------------------------------------------------------------


def test_acquire_consumes_token():
    clock, _ = make_clock()
    lim = RateLimiter(rate=10, capacity=10, clock=clock)
    before = lim.available_tokens()
    lim.acquire()
    assert lim.available_tokens() == pytest.approx(before - 1)


def test_acquire_raises_when_empty():
    clock, _ = make_clock()
    lim = RateLimiter(rate=1, capacity=1, clock=clock)
    lim.acquire()
    with pytest.raises(RateLimitExceededError):
        lim.acquire()


def test_acquire_retry_after_positive():
    clock, _ = make_clock()
    lim = RateLimiter(rate=1, capacity=1, clock=clock)
    lim.acquire()
    with pytest.raises(RateLimitExceededError) as exc_info:
        lim.acquire()
    assert exc_info.value.retry_after > 0


def test_acquire_passes_tool_name_to_error():
    clock, _ = make_clock()
    lim = RateLimiter(rate=1, capacity=1, clock=clock)
    lim.acquire()
    with pytest.raises(RateLimitExceededError) as exc_info:
        lim.acquire(tool_name="search")
    assert exc_info.value.tool_name == "search"


# ---------------------------------------------------------------------------
# RateLimiter — refill
# ---------------------------------------------------------------------------


def test_refill_restores_token():
    clock, advance = make_clock()
    lim = RateLimiter(rate=1, capacity=1, clock=clock)
    lim.acquire()
    advance(1.0)
    lim.acquire()  # should succeed after 1s at rate=1


def test_refill_caps_at_capacity():
    clock, advance = make_clock()
    lim = RateLimiter(rate=10, capacity=5, clock=clock)
    lim._tokens = 0.0
    advance(100.0)  # would be 1000 tokens without cap
    assert lim.available_tokens() == pytest.approx(5)


def test_available_tokens_after_partial_refill():
    clock, advance = make_clock()
    lim = RateLimiter(rate=10, capacity=10, clock=clock)
    lim._tokens = 0.0
    lim._last_refill = clock()
    advance(0.5)
    assert lim.available_tokens() == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# RateLimiter — try_acquire
# ---------------------------------------------------------------------------


def test_try_acquire_returns_true_when_tokens():
    clock, _ = make_clock()
    lim = RateLimiter(rate=10, capacity=10, clock=clock)
    assert lim.try_acquire() is True


def test_try_acquire_returns_false_when_empty():
    clock, _ = make_clock()
    lim = RateLimiter(rate=1, capacity=1, clock=clock)
    lim.acquire()
    assert lim.try_acquire() is False


# ---------------------------------------------------------------------------
# RateLimiter — reset
# ---------------------------------------------------------------------------


def test_reset_refills_bucket():
    clock, _ = make_clock()
    lim = RateLimiter(rate=1, capacity=1, clock=clock)
    lim.acquire()
    lim.reset()
    assert lim.available_tokens() == pytest.approx(1.0)


def test_reset_allows_acquire():
    clock, _ = make_clock()
    lim = RateLimiter(rate=1, capacity=1, clock=clock)
    lim.acquire()
    lim.reset()
    lim.acquire()  # should not raise


# ---------------------------------------------------------------------------
# ToolRateLimiter — registration
# ---------------------------------------------------------------------------


def test_tool_rate_limiter_add():
    trl = ToolRateLimiter()
    lim = trl.add("search", rate=5)
    assert isinstance(lim, RateLimiter)
    assert trl.has_limiter("search")


def test_tool_rate_limiter_register():
    clock, _ = make_clock()
    lim = RateLimiter(rate=3, clock=clock)
    trl = ToolRateLimiter()
    trl.register("fetch", lim)
    assert trl.limiter_for("fetch") is lim


def test_tool_rate_limiter_remove():
    trl = ToolRateLimiter()
    trl.add("search", rate=5)
    trl.remove("search")
    assert not trl.has_limiter("search")


def test_tool_rate_limiter_remove_unknown_raises():
    trl = ToolRateLimiter()
    with pytest.raises(KeyError):
        trl.remove("nope")


def test_tool_rate_limiter_limiter_for_unknown_raises():
    trl = ToolRateLimiter()
    with pytest.raises(KeyError):
        trl.limiter_for("nope")


def test_tool_rate_limiter_tool_names_sorted():
    trl = ToolRateLimiter()
    trl.add("z", rate=1)
    trl.add("a", rate=1)
    trl.add("m", rate=1)
    assert trl.tool_names() == ["a", "m", "z"]


def test_tool_rate_limiter_len():
    trl = ToolRateLimiter()
    trl.add("a", rate=1)
    trl.add("b", rate=1)
    assert len(trl) == 2


def test_tool_rate_limiter_repr():
    trl = ToolRateLimiter()
    assert "ToolRateLimiter" in repr(trl)


# ---------------------------------------------------------------------------
# ToolRateLimiter — acquire per-tool
# ---------------------------------------------------------------------------


def test_per_tool_acquire_ok():
    clock, _ = make_clock()
    trl = ToolRateLimiter()
    trl.add("search", rate=10, clock=clock)
    trl.acquire("search")  # should not raise


def test_per_tool_acquire_raises_when_exhausted():
    clock, _ = make_clock()
    trl = ToolRateLimiter()
    trl.add("search", rate=1, capacity=1, clock=clock)
    trl.acquire("search")
    with pytest.raises(RateLimitExceededError) as exc_info:
        trl.acquire("search")
    assert exc_info.value.tool_name == "search"


def test_unregistered_tool_passes_through():
    clock, _ = make_clock()
    trl = ToolRateLimiter()
    # no limiter for "fetch" — should not raise
    trl.acquire("fetch")


# ---------------------------------------------------------------------------
# ToolRateLimiter — global limiter
# ---------------------------------------------------------------------------


def test_global_limiter_gates_all_tools():
    clock, _ = make_clock()
    global_lim = RateLimiter(rate=1, capacity=1, clock=clock)
    trl = ToolRateLimiter(global_limiter=global_lim)
    trl.acquire("any_tool")
    with pytest.raises(RateLimitExceededError) as exc_info:
        trl.acquire("other_tool")
    assert exc_info.value.tool_name is None  # global error has no tool name


def test_global_plus_per_tool_both_checked():
    clock, advance = make_clock()
    global_lim = RateLimiter(rate=10, capacity=10, clock=clock)
    trl = ToolRateLimiter(global_limiter=global_lim)
    trl.add("search", rate=1, capacity=1, clock=clock)
    trl.acquire("search")
    # global still has tokens but per-tool is exhausted
    with pytest.raises(RateLimitExceededError):
        trl.acquire("search")


# ---------------------------------------------------------------------------
# ToolRateLimiter — try_acquire
# ---------------------------------------------------------------------------


def test_try_acquire_true_when_ok():
    clock, _ = make_clock()
    trl = ToolRateLimiter()
    trl.add("search", rate=10, clock=clock)
    assert trl.try_acquire("search") is True


def test_try_acquire_false_when_exhausted():
    clock, _ = make_clock()
    trl = ToolRateLimiter()
    trl.add("search", rate=1, capacity=1, clock=clock)
    trl.try_acquire("search")
    assert trl.try_acquire("search") is False


def test_try_acquire_global_false():
    clock, _ = make_clock()
    global_lim = RateLimiter(rate=1, capacity=1, clock=clock)
    trl = ToolRateLimiter(global_limiter=global_lim)
    trl.try_acquire("a")
    assert trl.try_acquire("b") is False


# ---------------------------------------------------------------------------
# ToolRateLimiter — wrap decorator
# ---------------------------------------------------------------------------


def test_wrap_calls_function():
    clock, _ = make_clock()
    trl = ToolRateLimiter()
    trl.add("add", rate=10, clock=clock)

    @trl.wrap("add")
    def add(x, y):
        return x + y

    assert add(x=1, y=2) == 3


def test_wrap_raises_when_exhausted():
    clock, _ = make_clock()
    trl = ToolRateLimiter()
    trl.add("add", rate=1, capacity=1, clock=clock)

    @trl.wrap("add")
    def add(x, y):
        return x + y

    add(x=1, y=2)
    with pytest.raises(RateLimitExceededError):
        add(x=3, y=4)


def test_wrap_passes_positional_args():
    clock, _ = make_clock()
    trl = ToolRateLimiter()
    trl.add("add", rate=10, clock=clock)

    @trl.wrap("add")
    def add(x, y):
        return x + y

    assert add(1, 2) == 3
    assert add(1, y=2) == 3


def test_wrap_preserves_metadata():
    clock, _ = make_clock()
    trl = ToolRateLimiter()
    trl.add("greet", rate=10, clock=clock)

    @trl.wrap("greet")
    def greet(name):
        """Return a greeting."""
        return f"hi {name}"

    assert greet.__name__ == "greet"
    assert greet.__doc__ == "Return a greeting."
    assert greet.__wrapped__ is not None


# ---------------------------------------------------------------------------
# ToolRateLimiter — reset
# ---------------------------------------------------------------------------


def test_reset_specific_tool():
    clock, _ = make_clock()
    trl = ToolRateLimiter()
    trl.add("search", rate=1, capacity=1, clock=clock)
    trl.acquire("search")
    trl.reset("search")
    trl.acquire("search")  # should succeed after reset


def test_reset_all():
    clock, _ = make_clock()
    trl = ToolRateLimiter()
    trl.add("a", rate=1, capacity=1, clock=clock)
    trl.add("b", rate=1, capacity=1, clock=clock)
    trl.acquire("a")
    trl.acquire("b")
    trl.reset()
    trl.acquire("a")
    trl.acquire("b")


def test_reset_unknown_tool_raises():
    trl = ToolRateLimiter()
    with pytest.raises(KeyError):
        trl.reset("nope")


def test_reset_all_includes_global():
    clock, _ = make_clock()
    global_lim = RateLimiter(rate=1, capacity=1, clock=clock)
    trl = ToolRateLimiter(global_limiter=global_lim)
    trl.acquire("any")
    trl.reset()
    trl.acquire("other")  # global should be reset too
