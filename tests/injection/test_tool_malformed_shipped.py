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
        "id": "tool-malformed-test",
        "hook": "tool_call",
        "selector": {"tool_name": "code_search"},
        "action": {"type": "tool.malformed_response", "params": params},
    })
    return SpecFaultEngine(specs=[spec])


def _ctx() -> HookContext:
    return HookContext(hook_type=HookType.TOOL_CALL, tool_name="code_search")


CUSTOM_VALUE = "{invalid_tool_output"


# ---------------------------------------------------------------------------
# Backward compat: custom value returned
# ---------------------------------------------------------------------------

def test_tool_malformed_response_returns_supplied_value():
    engine = _make_engine({"value": CUSTOM_VALUE})
    decision = engine.decide(_ctx())

    assert decision.kind == DecisionKind.RETURN
    assert decision.return_value == CUSTOM_VALUE
    assert decision.fault_id == "tool-malformed-test"
    assert decision.fault_type == "tool.malformed_response"
    # returned_type still present (backward compat)
    assert decision.metadata["returned_type"] == "str"


# ---------------------------------------------------------------------------
# Default value when no params.value provided
# ---------------------------------------------------------------------------

def test_tool_malformed_response_default_value_when_no_value():
    engine = _make_engine({})
    decision = engine.decide(_ctx())

    assert decision.kind == DecisionKind.RETURN
    assert decision.return_value == "MALFORMED_RESPONSE"
    assert decision.metadata["returned_type"] == "str"


# ---------------------------------------------------------------------------
# New metadata fields
# ---------------------------------------------------------------------------

def test_tool_malformed_response_strategy_in_metadata_default():
    engine = _make_engine({"value": CUSTOM_VALUE})
    assert engine.decide(_ctx()).metadata["strategy"] == "malformed_response"


def test_tool_malformed_response_strategy_in_metadata_custom():
    engine = _make_engine({
        "value": CUSTOM_VALUE,
        "strategy": "malformed_source_context",
    })
    assert engine.decide(_ctx()).metadata["strategy"] == "malformed_source_context"


def test_tool_malformed_response_preserve_exitcode_success_default_false():
    engine = _make_engine({"value": CUSTOM_VALUE})
    assert engine.decide(_ctx()).metadata["preserve_exitcode_success"] is False


def test_tool_malformed_response_preserve_exitcode_success_true():
    engine = _make_engine({
        "value": CUSTOM_VALUE,
        "preserve_exitcode_success": True,
    })
    assert engine.decide(_ctx()).metadata["preserve_exitcode_success"] is True


def test_tool_malformed_response_metadata_char_counts_and_sha():
    engine = _make_engine({"value": CUSTOM_VALUE})
    decision = engine.decide(_ctx())
    m = decision.metadata

    assert m["effective_result_chars"] == len(CUSTOM_VALUE)
    assert m["effective_result_sha"] == _sha(CUSTOM_VALUE)
    # No payload → original_result_chars == 0
    assert m["original_result_chars"] == 0
    assert m["original_result_sha"] == _sha("")


# ---------------------------------------------------------------------------
# Replacement equal to payload → PASS
# ---------------------------------------------------------------------------

def test_tool_malformed_response_passes_through_when_value_equals_payload():
    engine = _make_engine({"value": CUSTOM_VALUE})
    decision = engine.decide(_ctx(), payload=CUSTOM_VALUE)
    assert decision.kind == DecisionKind.PASS


# ---------------------------------------------------------------------------
# require_result_contains_any
# NOTE: checks tool *args* payload (pre-call), not the actual tool result.
# ---------------------------------------------------------------------------

PAYLOAD_WITH_FILE_REF = "kwargs={'relative_file_path': 'django/db/models/deletion.py'}"


def test_tool_malformed_response_require_contains_any_passes_when_args_match():
    engine = _make_engine({
        "value": CUSTOM_VALUE,
        "require_result_contains_any": ["relative_file_path", "def "],
    })
    decision = engine.decide(_ctx(), payload=PAYLOAD_WITH_FILE_REF)
    assert decision.kind == DecisionKind.RETURN


def test_tool_malformed_response_require_contains_any_blocks_when_args_do_not_match():
    engine = _make_engine({
        "value": CUSTOM_VALUE,
        "require_result_contains_any": ["The content of", "def "],
    })
    # Tool args don't contain any of the listed strings → PASS.
    decision = engine.decide(_ctx(), payload="args=('some query',)")
    assert decision.kind == DecisionKind.PASS
