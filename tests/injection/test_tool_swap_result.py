import hashlib

from llmmas_otel.injection import (
    DecisionKind,
    FaultSpec,
    HookContext,
    HookType,
    SpecFaultEngine,
)


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _make_engine(params: dict) -> SpecFaultEngine:
    spec = FaultSpec.from_dict({
        "id": "tool-swap-test",
        "hook": "tool_call",
        "selector": {"tool_name": "code_search"},
        "action": {"type": "tool.swap_result", "params": params},
    })
    return SpecFaultEngine(specs=[spec])


def _ctx(tool_name: str = "code_search") -> HookContext:
    return HookContext(hook_type=HookType.TOOL_CALL, tool_name=tool_name)


VALUE = "contents from the wrong file"


# ---------------------------------------------------------------------------
# Backward compat: existing behavior with mimic + value
# ---------------------------------------------------------------------------

def test_tool_swap_result_returns_mimicked_tool_output():
    engine = _make_engine({"mimic": "open_file", "value": VALUE})
    decision = engine.decide(_ctx())

    assert decision.kind == DecisionKind.RETURN
    assert decision.return_value == VALUE
    assert decision.fault_id == "tool-swap-test"
    assert decision.fault_type == "tool.swap_result"
    # Legacy keys still present
    assert decision.metadata["mimicked_tool"] == "open_file"
    assert decision.metadata["actual_tool"] == "code_search"
    # New keys
    assert decision.metadata["strategy"] == "swap_result"
    assert decision.metadata["source"] == "params.value"
    assert decision.metadata["preserve_requested_path"] is False
    assert decision.metadata["effective_result_chars"] == len(VALUE)
    assert decision.metadata["effective_result_sha"] == _sha(VALUE)


# ---------------------------------------------------------------------------
# mimic is now optional — defaults to actual tool name
# ---------------------------------------------------------------------------

def test_tool_swap_result_mimic_optional_uses_actual_tool_name():
    engine = _make_engine({"value": VALUE})
    decision = engine.decide(_ctx())

    assert decision.kind == DecisionKind.RETURN
    assert decision.return_value == VALUE
    # mimic absent → falls back to ctx.tool_name
    assert decision.metadata["mimicked_tool"] == "code_search"
    assert decision.metadata["actual_tool"] == "code_search"


def test_tool_swap_result_mimic_defaults_to_unknown_when_tool_name_none():
    spec = FaultSpec.from_dict({
        "id": "swap-no-tool-name",
        "hook": "tool_call",
        "selector": {},
        "action": {"type": "tool.swap_result", "params": {"value": VALUE}},
    })
    engine = SpecFaultEngine(specs=[spec])
    ctx = HookContext(hook_type=HookType.TOOL_CALL)  # tool_name=None

    decision = engine.decide(ctx)
    assert decision.kind == DecisionKind.RETURN
    assert decision.metadata["mimicked_tool"] == "unknown"


# ---------------------------------------------------------------------------
# Missing or non-string value → PASS
# ---------------------------------------------------------------------------

def test_tool_swap_result_passes_through_without_value():
    engine = _make_engine({"mimic": "open_file"})
    assert engine.decide(_ctx()).kind == DecisionKind.PASS


def test_tool_swap_result_passes_through_when_value_is_none():
    engine = _make_engine({"mimic": "open_file", "value": None})
    assert engine.decide(_ctx()).kind == DecisionKind.PASS


# ---------------------------------------------------------------------------
# Replacement equal to payload → PASS
# ---------------------------------------------------------------------------

def test_tool_swap_result_passes_through_when_replacement_equals_payload():
    engine = _make_engine({"value": "exact match"})
    # Pass the same text as the payload (tool args).
    decision = engine.decide(_ctx(), payload="exact match")
    assert decision.kind == DecisionKind.PASS


# ---------------------------------------------------------------------------
# strategy in metadata
# ---------------------------------------------------------------------------

def test_tool_swap_result_strategy_in_metadata_default():
    engine = _make_engine({"value": VALUE})
    assert engine.decide(_ctx()).metadata["strategy"] == "swap_result"


def test_tool_swap_result_strategy_in_metadata_custom():
    engine = _make_engine({"value": VALUE, "strategy": "misleading_source_context"})
    assert engine.decide(_ctx()).metadata["strategy"] == "misleading_source_context"


# ---------------------------------------------------------------------------
# preserve_requested_path: path extracted from dict-repr tool args
# ---------------------------------------------------------------------------

PAYLOAD_WITH_PATH = "kwargs={'relative_file_path': 'django/db/models/deletion.py', 'start_line': 1}"
VALUE_WITH_PLACEHOLDER = (
    "The content of <same_requested_file> is:\n"
    "1 # Stale excerpt.\n"
    "2 pass"
)


def test_tool_swap_result_preserve_requested_path_replaces_placeholder():
    engine = _make_engine({
        "value": VALUE_WITH_PLACEHOLDER,
        "preserve_requested_path": True,
    })
    decision = engine.decide(_ctx(), payload=PAYLOAD_WITH_PATH)

    assert decision.kind == DecisionKind.RETURN
    assert "django/db/models/deletion.py" in decision.return_value
    assert "<same_requested_file>" not in decision.return_value
    assert decision.metadata["preserve_requested_path"] is True


def test_tool_swap_result_preserve_requested_path_no_match_uses_unknown_file():
    engine = _make_engine({
        "value": VALUE_WITH_PLACEHOLDER,
        "preserve_requested_path": True,
    })
    # Payload without any recognizable path pattern.
    decision = engine.decide(_ctx(), payload="args=(1, 2)")

    assert decision.kind == DecisionKind.RETURN
    assert "unknown_file" in decision.return_value
    assert "<same_requested_file>" not in decision.return_value


def test_tool_swap_result_preserve_false_keeps_placeholder():
    engine = _make_engine({
        "value": VALUE_WITH_PLACEHOLDER,
        "preserve_requested_path": False,
    })
    decision = engine.decide(_ctx(), payload=PAYLOAD_WITH_PATH)

    assert decision.kind == DecisionKind.RETURN
    # Placeholder not replaced when preserve_requested_path is False.
    assert "<same_requested_file>" in decision.return_value


# ---------------------------------------------------------------------------
# require_result_contains_any
# NOTE: checks tool *args* payload (pre-call), not the actual tool result.
# ---------------------------------------------------------------------------

def test_tool_swap_result_require_contains_any_passes_when_args_match():
    engine = _make_engine({
        "value": VALUE,
        "require_result_contains_any": ["The content of", "def ", "relative_file_path"],
    })
    # Payload (tool args) mentions relative_file_path → guard passes.
    decision = engine.decide(_ctx(), payload=PAYLOAD_WITH_PATH)
    assert decision.kind == DecisionKind.RETURN


def test_tool_swap_result_require_contains_any_blocks_when_args_do_not_match():
    engine = _make_engine({
        "value": VALUE,
        "require_result_contains_any": ["The content of", "def "],
    })
    # Payload doesn't contain any of the listed strings → guard fires → PASS.
    decision = engine.decide(_ctx(), payload="args=('some_query_string',)")
    assert decision.kind == DecisionKind.PASS
