"""
Tests for span_factory.py context propagation.

Verifies that agent_id and step_index set by agent_step() are visible to
llm_call() and environment_action() HookContexts, enabling selectors like
  agent_id: "Navigator Interpreter"
  step_index: 0
to fire on LLM and tool hooks that do not pass these values explicitly.
"""
from __future__ import annotations

from opentelemetry.sdk.trace import TracerProvider

from llmmas_otel.injection import (
    DecisionKind,
    FaultSpec,
    HookContext,
    HookType,
    SpecFaultEngine,
    enable_fault_injection,
    disable_fault_injection,
)
from llmmas_otel.span_factory import SpanFactory


def _make_factory() -> SpanFactory:
    provider = TracerProvider()
    from opentelemetry import trace
    trace.set_tracer_provider(provider)
    return SpanFactory()


# ── LLM hook: step_index propagated from agent_step ───────────────────────────

def test_llm_call_inherits_step_index_from_agent_step():
    """F07 selector (step_index: 0) must fire when llm_call is inside agent_step(step_index=0)."""
    captured: list[HookContext] = []

    spec = FaultSpec.from_dict({
        "id": "test-llm-step-index",
        "hook": "llm_call",
        "selector": {"agent_id": "Planner", "step_index": 0},
        "action": {"type": "llm.rate_limit", "params": {}},
    })

    class CapturingEngine(SpecFaultEngine):
        def decide(self, ctx, payload=None):
            captured.append(ctx)
            return super().decide(ctx, payload)

    engine = CapturingEngine(specs=[spec])
    enable_fault_injection(engine)

    factory = _make_factory()
    try:
        with factory.agent_step(agent_id="Planner", step_index=0):
            with factory.llm_call(provider_name="test", model="test-model") as llm_ctx:
                pass

        assert captured, "Engine.decide was not called"
        ctx = captured[-1]
        assert ctx.agent_id == "Planner", f"Expected agent_id='Planner', got {ctx.agent_id!r}"
        assert ctx.step_index == 0, f"Expected step_index=0, got {ctx.step_index!r}"
    finally:
        disable_fault_injection()


def test_llm_call_does_not_inherit_step_index_outside_agent_step():
    """Outside agent_step(), step_index in LLM HookContext must be None."""
    captured: list[HookContext] = []

    spec = FaultSpec.from_dict({
        "id": "test-llm-no-step",
        "hook": "llm_call",
        "selector": {},
        "action": {"type": "llm.rate_limit", "params": {}},
    })

    class CapturingEngine(SpecFaultEngine):
        def decide(self, ctx, payload=None):
            captured.append(ctx)
            return super().decide(ctx, payload)

    engine = CapturingEngine(specs=[spec])
    enable_fault_injection(engine)

    factory = _make_factory()
    try:
        with factory.llm_call(provider_name="test", model="test-model"):
            pass

        assert captured
        ctx = captured[-1]
        assert ctx.step_index is None, f"step_index should be None outside agent_step, got {ctx.step_index!r}"
    finally:
        disable_fault_injection()


# ── Tool hook: agent_id and step_index propagated from agent_step ─────────────

def test_tool_call_inherits_agent_id_from_agent_step():
    """F08 selector (agent_id: 'Navigator Interpreter') must fire when tool_call is inside agent_step."""
    captured: list[HookContext] = []

    spec = FaultSpec.from_dict({
        "id": "test-tool-agent-id",
        "hook": "tool_call",
        "selector": {"agent_id": "Navigator Interpreter", "tool_name": "open_file"},
        "action": {"type": "tool.malformed_response", "params": {"value": "BAD"}},
    })

    class CapturingEngine(SpecFaultEngine):
        def decide(self, ctx, payload=None):
            captured.append(ctx)
            return super().decide(ctx, payload)

    engine = CapturingEngine(specs=[spec])
    enable_fault_injection(engine)

    factory = _make_factory()
    try:
        with factory.agent_step(agent_id="Navigator Interpreter", step_index=2):
            with factory.tool_call(tool_name="open_file") as tc:
                pass

        assert captured
        ctx = captured[-1]
        assert ctx.agent_id == "Navigator Interpreter", f"Got {ctx.agent_id!r}"
        assert ctx.step_index == 2, f"Got step_index={ctx.step_index!r}"
        assert ctx.tool_name == "open_file"
    finally:
        disable_fault_injection()


def test_tool_call_agent_id_is_none_outside_agent_step():
    """Outside agent_step(), tool HookContext.agent_id must be None."""
    captured: list[HookContext] = []

    spec = FaultSpec.from_dict({
        "id": "test-tool-no-agent",
        "hook": "tool_call",
        "selector": {},
        "action": {"type": "tool.malformed_response", "params": {"value": "X"}},
    })

    class CapturingEngine(SpecFaultEngine):
        def decide(self, ctx, payload=None):
            captured.append(ctx)
            return super().decide(ctx, payload)

    engine = CapturingEngine(specs=[spec])
    enable_fault_injection(engine)

    factory = _make_factory()
    try:
        with factory.tool_call(tool_name="search"):
            pass

        assert captured
        ctx = captured[-1]
        assert ctx.agent_id is None, f"Expected None outside agent_step, got {ctx.agent_id!r}"
    finally:
        disable_fault_injection()


# ── Context resets after agent_step exits ─────────────────────────────────────

def test_context_resets_after_agent_step():
    """_CURRENT_AGENT_ID and _CURRENT_STEP_INDEX must be None after agent_step exits."""
    from llmmas_otel.span_factory import _CURRENT_AGENT_ID, _CURRENT_STEP_INDEX

    factory = _make_factory()
    with factory.agent_step(agent_id="Editor Interpreter", step_index=5):
        assert _CURRENT_AGENT_ID.get() == "Editor Interpreter"
        assert _CURRENT_STEP_INDEX.get() == 5

    assert _CURRENT_AGENT_ID.get() is None, "agent_id context var not reset after agent_step"
    assert _CURRENT_STEP_INDEX.get() is None, "step_index context var not reset after agent_step"


def test_context_resets_after_agent_step_exception():
    """Context vars must reset even when agent_step body raises."""
    from llmmas_otel.span_factory import _CURRENT_AGENT_ID, _CURRENT_STEP_INDEX

    factory = _make_factory()
    try:
        with factory.agent_step(agent_id="Planner", step_index=1):
            raise RuntimeError("simulated failure")
    except RuntimeError:
        pass

    assert _CURRENT_AGENT_ID.get() is None, "agent_id not reset after exception"
    assert _CURRENT_STEP_INDEX.get() is None, "step_index not reset after exception"
