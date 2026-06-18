from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .types import HookType


# ---------------------------------------------------------------------------
# Occurrence alias helpers
# ---------------------------------------------------------------------------

_OCCURRENCE_NAMES: dict[str, int] = {"first": 1, "second": 2, "third": 3}

_SEMANTIC_OCCURRENCE_HINT = (
    "Semantic occurrence strings like 'before_first_editor_file' are not supported. "
    "Use a positive integer or one of: first, second, third."
)


def _resolve_occurrence(occ: Any) -> int:
    """Resolve the `occurrence` YAML alias to a 1-based positive integer."""
    if isinstance(occ, bool):
        raise ValueError(f"occurrence must be a string or positive integer, got bool {occ!r}")
    if isinstance(occ, int):
        if occ < 1:
            raise ValueError(f"occurrence must be a positive integer, got {occ!r}")
        return occ
    if isinstance(occ, str):
        lowered = occ.strip().lower()
        if lowered in _OCCURRENCE_NAMES:
            return _OCCURRENCE_NAMES[lowered]
        try:
            val = int(lowered)
            if val < 1:
                raise ValueError(f"occurrence must be a positive integer, got {occ!r}")
            return val
        except ValueError:
            pass
        raise ValueError(
            f"Unsupported occurrence value {occ!r}. "
            + _SEMANTIC_OCCURRENCE_HINT
        )
    raise ValueError(
        f"occurrence must be a string or positive integer, got {type(occ).__name__!r}"
    )


@dataclass(frozen=True)
class FaultSelector:
    """
    Matches where a fault applies. All fields are optional; absent fields are 'don't care'.
    Keys not recognized are stored in `extras`.

    ``match_index`` (alias: ``occurrence``) is a 1-based positive integer.  After all
    other selector fields match, the engine fires this spec only on the Nth matching
    opportunity within the current session.  If absent, the spec fires on every match.
    """
    phase_name: Optional[str] = None
    phase_order: Optional[int] = None

    agent_id: Optional[str] = None
    step_index: Optional[int] = None

    source_agent_id: Optional[str] = None
    target_agent_id: Optional[str] = None
    edge_id: Optional[str] = None
    message_id: Optional[str] = None
    channel: Optional[str] = None

    tool_name: Optional[str] = None
    tool_type: Optional[str] = None
    tool_call_id: Optional[str] = None

    match_index: Optional[int] = None

    extras: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "FaultSelector":
        known = {
            "phase_name", "phase_order",
            "agent_id", "step_index",
            "source_agent_id", "target_agent_id", "edge_id", "message_id", "channel",
            "tool_name", "tool_type", "tool_call_id",
            "match_index",
        }
        # 'occurrence' is a user-facing alias for match_index; resolved here, not stored.
        alias_keys = {"occurrence"}
        kwargs = {k: d.get(k) for k in known if k in d}
        extras = {k: v for k, v in d.items() if k not in known and k not in alias_keys}

        # Validate match_index if provided directly.
        if "match_index" in kwargs:
            mi = kwargs["match_index"]
            if mi is not None and (not isinstance(mi, int) or isinstance(mi, bool) or mi < 1):
                raise ValueError(
                    f"selector.match_index must be a positive integer, got {mi!r}"
                )

        # Resolve occurrence alias; match_index wins if both are present.
        if "match_index" not in kwargs and "occurrence" in d:
            kwargs["match_index"] = _resolve_occurrence(d["occurrence"])

        return FaultSelector(**kwargs, extras=extras)


@dataclass(frozen=True)
class FaultAction:
    """
    What to do when a selector matches.
    Examples:
      - type: "a2a.truncate" params: {"max_chars": 80}
      - type: "a2a.drop"
      - type: "tool.not_installed"
    """
    type: str
    params: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "FaultAction":
        if "type" not in d or not isinstance(d["type"], str) or not d["type"].strip():
            raise ValueError("Fault action must have a non-empty string field 'type'")
        params = d.get("params") or {}
        if not isinstance(params, dict):
            raise ValueError("Fault action 'params' must be a dict if provided")
        return FaultAction(type=d["type"].strip(), params=params)


@dataclass(frozen=True)
class FaultLimits:
    """
    Simple activation limits. M2.2 will implement these.
    - probability: [0,1]
    - max_times: max number of applications (per session by default)
    """
    probability: float = 1.0
    max_times: Optional[int] = None

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "FaultLimits":
        prob = d.get("probability", 1.0)
        if not isinstance(prob, (int, float)) or prob < 0.0 or prob > 1.0:
            raise ValueError("limits.probability must be a number in [0,1]")
        max_times = d.get("max_times", None)
        if max_times is not None and (not isinstance(max_times, int) or max_times <= 0):
            raise ValueError("limits.max_times must be a positive int if provided")
        return FaultLimits(probability=float(prob), max_times=max_times)


@dataclass(frozen=True)
class FaultSpec:
    """
    One fault specification entry loaded from YAML/JSON.
    """
    id: str
    hooks: list[HookType]
    selector: FaultSelector
    action: FaultAction
    limits: FaultLimits = field(default_factory=FaultLimits)
    description: Optional[str] = None

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "FaultSpec":
        # id
        fid = d.get("id")
        if not isinstance(fid, str) or not fid.strip():
            raise ValueError("Fault must have a non-empty string field 'id'")
        fid = fid.strip()

        # hooks: accept 'hook' or 'hooks'
        hooks_raw = d.get("hooks", d.get("hook"))
        if hooks_raw is None:
            raise ValueError(f"Fault '{fid}' must have 'hook' or 'hooks'")
        if isinstance(hooks_raw, str):
            hooks_list = [hooks_raw]
        elif isinstance(hooks_raw, list) and all(isinstance(x, str) for x in hooks_raw):
            hooks_list = hooks_raw
        else:
            raise ValueError(f"Fault '{fid}': 'hook(s)' must be a string or list of strings")

        hooks: list[HookType] = []
        for h in hooks_list:
            try:
                hooks.append(HookType(h))
            except Exception:
                raise ValueError(f"Fault '{fid}': unknown hook '{h}'. Allowed: {[e.value for e in HookType]}")

        # selector
        sel_raw = d.get("selector") or {}
        if not isinstance(sel_raw, dict):
            raise ValueError(f"Fault '{fid}': 'selector' must be a dict")
        selector = FaultSelector.from_dict(sel_raw)

        # action
        act_raw = d.get("action")
        if not isinstance(act_raw, dict):
            raise ValueError(f"Fault '{fid}': 'action' must be a dict")
        action = FaultAction.from_dict(act_raw)

        # limits (optional)
        lim_raw = d.get("limits") or {}
        if not isinstance(lim_raw, dict):
            raise ValueError(f"Fault '{fid}': 'limits' must be a dict if provided")
        limits = FaultLimits.from_dict(lim_raw)

        desc = d.get("description")
        if desc is not None and not isinstance(desc, str):
            raise ValueError(f"Fault '{fid}': 'description' must be a string if provided")

        return FaultSpec(id=fid, hooks=hooks, selector=selector, action=action, limits=limits, description=desc)