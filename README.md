# tool-call-rate-limiter

Token-bucket rate limiter for AI agent tool calls.

Limit how many times an agent can call each tool per second. Supports per-tool limits, a global cap, non-blocking raises, blocking waits, and a decorator wrapper.

## Install

```bash
pip install tool-call-rate-limiter
```

## Quick start

```python
from tool_call_rate_limiter import ToolRateLimiter, RateLimiter

limiter = ToolRateLimiter()
limiter.add("search", rate=5)        # 5 calls/s, burst=5
limiter.add("fetch", rate=2)         # 2 calls/s, burst=2

# gate a call
limiter.acquire("search")            # OK; raises RateLimitExceededError if empty

# non-raising version
if limiter.try_acquire("search"):
    # call the tool
    pass

# decorator
@limiter.wrap("search")
def search(**kwargs):
    ...
```

## Global limiter

```python
from tool_call_rate_limiter import RateLimiter, ToolRateLimiter

global_cap = RateLimiter(rate=20)    # max 20 tool calls/s across all tools
limiter = ToolRateLimiter(global_limiter=global_cap)
limiter.add("search", rate=5)
limiter.acquire("search")            # checks global cap first
```

## API

### `RateLimiter(rate, capacity=None, *, clock=None)`

| Method | Description |
|--------|-------------|
| `acquire(*, blocking=False, tool_name=None)` | Consume one token; raise or sleep |
| `try_acquire()` | Consume one token; return `bool` |
| `available_tokens()` | Current token count after refill |
| `reset()` | Refill to capacity |

### `ToolRateLimiter(*, global_limiter=None)`

| Method | Description |
|--------|-------------|
| `add(name, rate, capacity=None)` | Register per-tool limiter; returns it |
| `register(name, limiter)` | Register existing `RateLimiter` |
| `remove(name)` | Unregister |
| `acquire(tool_name, *, blocking=False)` | Gate a call |
| `try_acquire(tool_name)` | Non-raising gate; returns `bool` |
| `wrap(tool_name)` | Decorator factory |
| `reset(tool_name=None)` | Reset one or all limiters |
| `tool_names()` | Sorted list of registered names |

### `RateLimitExceededError`

```python
err.tool_name    # str | None  (None for global limiter)
err.retry_after  # float — seconds until next token
```

## License

MIT
