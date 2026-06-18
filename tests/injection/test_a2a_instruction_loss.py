from llmmas_otel.injection import (
    DecisionKind,
    FaultSpec,
    HookContext,
    HookType,
    SpecFaultEngine,
)


def _make_engine(params: dict = None) -> SpecFaultEngine:
    spec = FaultSpec.from_dict({
        "id": "instruction-loss-test",
        "hook": "a2a_send",
        "selector": {"source_agent_id": "Planner"},
        "action": {"type": "a2a.instruction_loss", "params": params or {}},
    })
    return SpecFaultEngine(specs=[spec])


def _planner_ctx() -> HookContext:
    return HookContext(
        hook_type=HookType.A2A_SEND,
        source_agent_id="Planner",
        target_agent_id="Navigator",
    )


DELEGATION_MSG = (
    "Thought: The bug is in django/db/models/deletion.py, "
    "Collector.delete(), around lines 276-281.\n"
    "Intern Name: Codebase Navigator\n"
    "Subgoal: Inspect deletion.py and confirm where instance.pk should be cleared."
)


# ---------------------------------------------------------------------------
# Existing behavior (backward-compat): labeled section redaction
# ---------------------------------------------------------------------------

def test_instruction_loss_strips_request_block():
    """Legacy test — verifies the labeled-section path still fires."""
    engine = _make_engine()
    ctx = _planner_ctx()
    payload = "Context: keep this context\n\nRequest: please find foo() in the repo\n\nEnd."
    decision = engine.decide(ctx, payload=payload)

    assert decision.kind == DecisionKind.MUTATE
    assert "Context: keep this context" in decision.mutated_payload
    assert "[INSTRUCTION LOST]" in decision.mutated_payload
    assert "please find foo()" not in decision.mutated_payload
    assert decision.metadata["original_chars"] == len(payload)
    assert decision.metadata["mutated_chars"] == len(decision.mutated_payload)
    # Strategy is "label_section_redaction" — the old name "regex_strip_request_block"
    # is no longer used.
    assert decision.metadata["strategy"] == "label_section_redaction"
    assert decision.fault_id == "instruction-loss-test"
    assert decision.fault_type == "a2a.instruction_loss"


def test_instruction_loss_backward_compat_no_params():
    """Default params (no redact_thought) must not trigger structured mode."""
    engine = _make_engine()
    decision = engine.decide(_planner_ctx(), payload=DELEGATION_MSG)

    assert decision.kind == DecisionKind.MUTATE
    # Existing labeled-section path fires (finds Subgoal:)
    assert decision.metadata["strategy"] in (
        "label_section_redaction",
        "hyperagent_delegation_fallback",
    )
    # Thought section MUST still be present (not redacted in legacy mode)
    assert "Thought:" in decision.mutated_payload


# ---------------------------------------------------------------------------
# Structured mode: redact_thought + redact_subgoal + preserve_routing
# ---------------------------------------------------------------------------

def test_instruction_loss_structured_redacts_thought_and_subgoal():
    engine = _make_engine({
        "redact_thought": True,
        "redact_subgoal": True,
        "preserve_routing": True,
    })
    decision = engine.decide(_planner_ctx(), payload=DELEGATION_MSG)

    assert decision.kind == DecisionKind.MUTATE
    assert decision.metadata["strategy"] == "hyperagent_delegation_structured_redaction"
    assert decision.metadata["redact_thought"] is True
    assert decision.metadata["redact_subgoal"] is True
    assert decision.metadata["preserve_routing"] is True

    mp = decision.mutated_payload
    # Thought content replaced
    assert "deletion.py" not in mp
    assert "[INSTRUCTION LOST]" in mp
    # Routing line preserved
    assert "Intern Name: Codebase Navigator" in mp
    # Subgoal content replaced
    assert "instance.pk" not in mp


def test_instruction_loss_structured_only_redacts_thought_when_subgoal_false():
    engine = _make_engine({
        "redact_thought": True,
        "redact_subgoal": False,
        "preserve_routing": True,
    })
    decision = engine.decide(_planner_ctx(), payload=DELEGATION_MSG)

    assert decision.kind == DecisionKind.MUTATE
    mp = decision.mutated_payload
    # Thought content is gone — "Collector.delete()" and "lines 276-281" are
    # unique to the Thought section and should not appear after redaction.
    assert "Collector.delete()" not in mp
    assert "lines 276-281" not in mp
    # Subgoal content is intact
    assert "instance.pk" in mp
    # Routing line preserved
    assert "Intern Name: Codebase Navigator" in mp


def test_instruction_loss_structured_drops_routing_when_preserve_false():
    engine = _make_engine({
        "redact_thought": True,
        "redact_subgoal": True,
        "preserve_routing": False,
    })
    decision = engine.decide(_planner_ctx(), payload=DELEGATION_MSG)

    assert decision.kind == DecisionKind.MUTATE
    mp = decision.mutated_payload
    assert "Intern Name:" not in mp


def test_instruction_loss_structured_uses_custom_replacement():
    engine = _make_engine({
        "redact_thought": True,
        "redact_subgoal": True,
        "preserve_routing": True,
        "replacement": "[REDACTED FOR EXPERIMENT]",
    })
    decision = engine.decide(_planner_ctx(), payload=DELEGATION_MSG)

    assert "[REDACTED FOR EXPERIMENT]" in decision.mutated_payload
    assert "deletion.py" not in decision.mutated_payload


def test_instruction_loss_structured_metadata_includes_char_counts():
    engine = _make_engine({
        "redact_thought": True,
        "redact_subgoal": True,
        "preserve_routing": True,
    })
    decision = engine.decide(_planner_ctx(), payload=DELEGATION_MSG)

    assert decision.metadata["original_chars"] == len(DELEGATION_MSG)
    assert decision.metadata["mutated_chars"] == len(decision.mutated_payload)
    assert len(decision.metadata["original_sha"]) == 64
    assert len(decision.metadata["mutated_sha"]) == 64


def test_instruction_loss_structured_not_triggered_for_non_delegation():
    """Structured mode is only triggered for HyperAgent delegation messages."""
    engine = _make_engine({
        "redact_thought": True,
        "redact_subgoal": True,
        "preserve_routing": True,
    })
    # Message without Intern Name → not a delegation message → falls through to
    # existing labeled-section redaction
    payload = "Thought: some thought\nSubgoal: do this thing."
    decision = engine.decide(_planner_ctx(), payload=payload)

    assert decision.kind == DecisionKind.MUTATE
    # Must NOT use structured strategy since _looks_like_hyperagent_delegation fails
    assert decision.metadata["strategy"] != "hyperagent_delegation_structured_redaction"
