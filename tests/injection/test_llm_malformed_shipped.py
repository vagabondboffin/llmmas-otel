"""Tests for llm.malformed_response decision and content-only helper."""

from types import SimpleNamespace

import pytest

from llmmas_otel.injection import (
    DecisionKind,
    FaultSpec,
    HookContext,
    HookType,
    SpecFaultEngine,
)
from llmmas_otel.integrations.hyperagent import _replace_llm_response_content


# ---------------------------------------------------------------------------
# spec_engine: decision shape
# ---------------------------------------------------------------------------

def _make_engine(params: dict) -> tuple[SpecFaultEngine, HookContext]:
    spec = FaultSpec.from_dict({
        "id": "llm-malformed-test",
        "hook": "llm_call",
        "selector": {"agent_id": "Planner"},
        "action": {"type": "llm.malformed_response", "params": params},
    })
    engine = SpecFaultEngine(specs=[spec])
    ctx = HookContext(hook_type=HookType.LLM_CALL, agent_id="Planner")
    return engine, ctx


def test_llm_malformed_response_default_mode_is_content_only():
    """No params → replacement_mode defaults to content_only."""
    engine, ctx = _make_engine({"value": "{invalid"})
    decision = engine.decide(ctx)

    assert decision.kind == DecisionKind.RETURN
    assert decision.return_value == "{invalid"
    assert decision.fault_id == "llm-malformed-test"
    assert decision.fault_type == "llm.malformed_response"
    assert decision.metadata["replacement_mode"] == "content_only"
    assert decision.metadata["strategy"] == "malformed_assistant_content"
    assert decision.metadata["returned_type"] == "str"


def test_llm_malformed_response_explicit_response_object_mode():
    """replacement_mode: response_object preserves the old raw-string path."""
    engine, ctx = _make_engine({
        "value": "BROKEN",
        "replacement_mode": "response_object",
    })
    decision = engine.decide(ctx)

    assert decision.kind == DecisionKind.RETURN
    assert decision.return_value == "BROKEN"
    assert decision.metadata["replacement_mode"] == "response_object"


def test_llm_malformed_response_custom_strategy():
    engine, ctx = _make_engine({
        "value": "bad",
        "strategy": "json_truncation",
    })
    decision = engine.decide(ctx)
    assert decision.metadata["strategy"] == "json_truncation"


def test_llm_malformed_response_default_value():
    """No value param → falls back to MALFORMED_LLM_RESPONSE sentinel."""
    engine, ctx = _make_engine({})
    decision = engine.decide(ctx)
    assert decision.return_value == "MALFORMED_LLM_RESPONSE"


# ---------------------------------------------------------------------------
# _replace_llm_response_content helper
# ---------------------------------------------------------------------------

def _make_attr_response(content: str) -> SimpleNamespace:
    message = SimpleNamespace(content=content, role="assistant")
    choice = SimpleNamespace(message=message, index=0)
    response = SimpleNamespace(choices=[choice], id="resp-1")
    # Simulate an AutoGen-style method that must survive
    response.message_retrieval_function = lambda _: [content]
    return response


def _make_dict_response(content: str) -> dict:
    return {
        "id": "resp-2",
        "choices": [{"message": {"role": "assistant", "content": content}, "index": 0}],
    }


def _make_mixed_response(content: str) -> SimpleNamespace:
    """Attr-style choices but dict-style message."""
    message = {"role": "assistant", "content": content}
    choice = SimpleNamespace(message=message, index=0)
    return SimpleNamespace(choices=[choice])


def test_replace_content_attr_style():
    resp = _make_attr_response("original text")
    result = _replace_llm_response_content(resp, "MALFORMED")
    assert result is resp  # same object
    assert resp.choices[0].message.content == "MALFORMED"
    # AutoGen method still present
    assert callable(resp.message_retrieval_function)


def test_replace_content_dict_style():
    resp = _make_dict_response("original")
    result = _replace_llm_response_content(resp, "MALFORMED")
    assert result is resp
    assert resp["choices"][0]["message"]["content"] == "MALFORMED"


def test_replace_content_mixed_style():
    resp = _make_mixed_response("original")
    result = _replace_llm_response_content(resp, "MALFORMED")
    assert result is resp
    assert resp.choices[0].message["content"] == "MALFORMED"


def test_replace_content_non_string_new_content():
    """new_content is coerced to str."""
    resp = _make_attr_response("original")
    _replace_llm_response_content(resp, {"bad": "json"})
    assert isinstance(resp.choices[0].message.content, str)
    assert "bad" in resp.choices[0].message.content


def test_replace_content_raises_on_unrecognized_shape():
    with pytest.raises(RuntimeError, match="could not locate"):
        _replace_llm_response_content("raw_string_response", "MALFORMED")
