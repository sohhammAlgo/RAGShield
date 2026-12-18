"""Independent authorisation for (future) tool calls.
Decisions depend ONLY on the call and a server-side policy. Retrieved document text and model output are never inputs
to authorisation, so injected text cannot grant itself permissions. Default policy: deny everything.
RAGShield currently exposes no tools; this guard exists and is tested so adding tools cannot bypass it."""
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: Any


@dataclass(frozen=True)
class ToolPolicy:
    allowed: dict[str, Callable[[dict], bool]] = field(default_factory=dict)  # tool name -> argument validator


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str


DENY_ALL = ToolPolicy()


def authorize(call: ToolCall, policy: ToolPolicy = DENY_ALL) -> Decision:
    validator = policy.allowed.get(call.name)
    if validator is None:
        return Decision(False, f"Tool '{call.name}' is not on the server-side allow-list.")
    if not isinstance(call.arguments, dict):
        return Decision(False, "Tool arguments must be an object.")
    try:
        ok = bool(validator(call.arguments))
    except Exception:
        return Decision(False, "Argument validation failed.")
    return Decision(ok, "Allowed by policy." if ok else "Arguments rejected by policy.")
