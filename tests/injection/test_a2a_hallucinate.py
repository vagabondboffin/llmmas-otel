from llmmas_otel.injection import (
    DecisionKind,
    FaultSpec,
    HookContext,
    HookType,
    SpecFaultEngine,
)
from llmmas_otel.injection.fixtures.a2a_templates import HALLUCINATION_TEMPLATES


def _make_engine(params: dict = None, selector: dict = None) -> tuple:
    spec = FaultSpec.from_dict({
        "id": "hallucinate-test",
        "hook": "a2a_send",
        "selector": selector or {"source_agent_id": "Navigator"},
        "action": {"type": "a2a.hallucinate", "params": params or {}},
    })
    return SpecFaultEngine(specs=[spec])


def _nav_ctx(**kwargs) -> HookContext:
    return HookContext(
        hook_type=HookType.A2A_SEND,
        source_agent_id="Navigator",
        target_agent_id="Planner",
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Template fallback (existing behavior)
# ---------------------------------------------------------------------------

def test_a2a_hallucinate_replaces_payload_with_role_template():
    engine = _make_engine()
    payload = "Real Navigator result: I found only partial context."
    decision = engine.decide(_nav_ctx(), payload=payload)

    assert decision.kind == DecisionKind.MUTATE
    assert decision.mutated_payload == HALLUCINATION_TEMPLATES["Navigator"]
    assert payload not in decision.mutated_payload
    assert decision.metadata["source"] == "fixture_template"
    assert decision.metadata["template_role"] == "Navigator"
    assert len(decision.metadata["original_sha"]) == 64
    assert all(c in "0123456789abcdef" for c in decision.metadata["original_sha"])
    assert decision.metadata["original_chars"] == len(payload)
    assert decision.metadata["mutated_chars"] == len(HALLUCINATION_TEMPLATES["Navigator"])
    assert decision.fault_id == "hallucinate-test"
    assert decision.fault_type == "a2a.hallucinate"


def test_a2a_hallucinate_passes_through_for_unknown_sender():
    spec = FaultSpec.from_dict({
        "id": "hallucinate-unknown-sender",
        "hook": "a2a_send",
        "selector": {},
        "action": {"type": "a2a.hallucinate"},
    })
    engine = SpecFaultEngine(specs=[spec])
    ctx = HookContext(
        hook_type=HookType.A2A_SEND,
        source_agent_id="Planner",
        target_agent_id="Navigator",
    )
    decision = engine.decide(ctx, payload="Planner message")
    assert decision.kind == DecisionKind.PASS


# ---------------------------------------------------------------------------
# params.replacement path
# ---------------------------------------------------------------------------

def test_a2a_hallucinate_uses_params_replacement_over_template():
    replacement = "Final answer: The bug is in src/wrong_module.py line 42."
    engine = _make_engine(params={"replacement": replacement})
    payload = "Real Navigator result: partial context."
    decision = engine.decide(_nav_ctx(), payload=payload)

    assert decision.kind == DecisionKind.MUTATE
    assert decision.mutated_payload == replacement
    assert decision.metadata["source"] == "params.replacement"
    assert decision.metadata["strategy"] == "yaml_replacement"
    assert decision.metadata["original_sha"] is not None
    assert decision.metadata["mutated_sha"] is not None
    assert decision.metadata["original_chars"] == len(payload)
    assert decision.metadata["mutated_chars"] == len(replacement)


def test_a2a_hallucinate_params_replacement_custom_strategy():
    engine = _make_engine(params={
        "replacement": "Hallucinated result.",
        "strategy": "baseline_trace_conditioned",
    })
    decision = engine.decide(_nav_ctx(), payload="some payload")
    assert decision.metadata["strategy"] == "baseline_trace_conditioned"


def test_a2a_hallucinate_empty_replacement_falls_back_to_template():
    """Empty or whitespace-only replacement must fall back to fixture template."""
    for bad in ("", "   ", "\n"):
        engine = _make_engine(params={"replacement": bad})
        payload = "Real Navigator result."
        decision = engine.decide(_nav_ctx(), payload=payload)
        assert decision.kind == DecisionKind.MUTATE
        assert decision.mutated_payload == HALLUCINATION_TEMPLATES["Navigator"]
        assert decision.metadata["source"] == "fixture_template"


def test_a2a_hallucinate_replacement_equals_payload_is_pass():
    payload = "some unchanged payload"
    engine = _make_engine(params={"replacement": payload})
    decision = engine.decide(_nav_ctx(), payload=payload)
    assert decision.kind == DecisionKind.PASS


def test_a2a_hallucinate_replacement_works_for_unknown_sender():
    """params.replacement fires even if there is no fixture template for the sender."""
    replacement = "Hallucinated from unknown agent."
    spec = FaultSpec.from_dict({
        "id": "hallucinate-unknown-with-replacement",
        "hook": "a2a_send",
        "selector": {"source_agent_id": "Planner"},
        "action": {"type": "a2a.hallucinate", "params": {"replacement": replacement}},
    })
    engine = SpecFaultEngine(specs=[spec])
    ctx = HookContext(
        hook_type=HookType.A2A_SEND,
        source_agent_id="Planner",
        target_agent_id="Navigator",
    )
    decision = engine.decide(ctx, payload="Original planner message.")
    assert decision.kind == DecisionKind.MUTATE
    assert decision.mutated_payload == replacement
    assert decision.metadata["source"] == "params.replacement"
