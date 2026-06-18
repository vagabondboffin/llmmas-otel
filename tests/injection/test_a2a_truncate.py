from llmmas_otel.injection import (
    DecisionKind,
    FaultSpec,
    HookContext,
    HookType,
    SpecFaultEngine,
)


def _make_engine(params: dict) -> SpecFaultEngine:
    spec = FaultSpec.from_dict({
        "id": "truncate-test",
        "hook": "a2a_send",
        "selector": {"source_agent_id": "Navigator"},
        "action": {"type": "a2a.truncate", "params": params},
    })
    return SpecFaultEngine(specs=[spec])


def _nav_ctx() -> HookContext:
    return HookContext(
        hook_type=HookType.A2A_SEND,
        source_agent_id="Navigator",
        target_agent_id="Planner",
    )


LONG_PAYLOAD = (
    "The content of src/django/models.py is:\n"
    "class MyModel(Model):\n"
    "    def save(self):\n"
    "        super().save()\n"
    "Code output: exit 0\n" + "x" * 600
)


# ---------------------------------------------------------------------------
# Backward-compatible: original behavior with only max_chars
# ---------------------------------------------------------------------------

def test_a2a_truncate_mutates_payload_to_max_chars():
    engine = _make_engine({"max_chars": 20})
    ctx = HookContext(
        hook_type=HookType.A2A_SEND,
        source_agent_id="Planner",
        target_agent_id="Navigator",
    )
    payload = "Context: this message is intentionally longer than twenty characters."
    spec = FaultSpec.from_dict({
        "id": "truncate-test",
        "hook": "a2a_send",
        "selector": {"source_agent_id": "Planner"},
        "action": {"type": "a2a.truncate", "params": {"max_chars": 20}},
    })
    engine2 = SpecFaultEngine(specs=[spec])
    decision = engine2.decide(ctx, payload=payload)

    assert decision.kind == DecisionKind.MUTATE
    assert decision.mutated_payload == payload[:20]
    assert len(decision.mutated_payload) <= 20
    assert decision.fault_id == "truncate-test"
    assert decision.fault_type == "a2a.truncate"
    # Backward-compat keys still present
    assert decision.metadata["original_len"] == len(payload)
    assert decision.metadata["new_len"] == 20
    assert decision.metadata["max_chars"] == 20
    # New keys also present
    assert decision.metadata["original_chars"] == len(payload)
    assert decision.metadata["mutated_chars"] == 20
    assert decision.metadata["mode"] == "prefix"
    assert decision.metadata["marker_added"] is False


def test_a2a_truncate_pass_when_payload_already_short():
    engine = _make_engine({"max_chars": 1000})
    decision = engine.decide(_nav_ctx(), payload="short")
    assert decision.kind == DecisionKind.PASS


# ---------------------------------------------------------------------------
# min_original_chars
# ---------------------------------------------------------------------------

def test_a2a_truncate_min_original_chars_skips_short_payload():
    engine = _make_engine({"max_chars": 50, "min_original_chars": 600})
    decision = engine.decide(_nav_ctx(), payload="x" * 100)
    assert decision.kind == DecisionKind.PASS


def test_a2a_truncate_min_original_chars_allows_long_payload():
    engine = _make_engine({"max_chars": 50, "min_original_chars": 60})
    decision = engine.decide(_nav_ctx(), payload="x" * 200)
    assert decision.kind == DecisionKind.MUTATE
    assert decision.mutated_payload == "x" * 50


# ---------------------------------------------------------------------------
# require_contains_any
# ---------------------------------------------------------------------------

def test_a2a_truncate_require_contains_any_blocks_when_absent():
    engine = _make_engine({
        "max_chars": 50,
        "require_contains_any": ["Code output:", "def "],
    })
    decision = engine.decide(_nav_ctx(), payload="x" * 200)
    assert decision.kind == DecisionKind.PASS


def test_a2a_truncate_require_contains_any_allows_when_present():
    engine = _make_engine({
        "max_chars": 50,
        "require_contains_any": ["Code output:", "def "],
    })
    payload = "Code output: some result\n" + "x" * 200
    decision = engine.decide(_nav_ctx(), payload=payload)
    assert decision.kind == DecisionKind.MUTATE
    assert len(decision.mutated_payload) <= 50


# ---------------------------------------------------------------------------
# append_marker
# ---------------------------------------------------------------------------

def test_a2a_truncate_append_marker_adds_suffix():
    marker = "\n...[TRUNCATED]..."
    engine = _make_engine({
        "max_chars": 30,
        "append_marker": True,
        "marker": marker,
    })
    payload = "x" * 200
    decision = engine.decide(_nav_ctx(), payload=payload)

    assert decision.kind == DecisionKind.MUTATE
    assert decision.mutated_payload.startswith("x" * 30)
    assert decision.mutated_payload.endswith(marker)
    assert decision.metadata["marker_added"] is True


def test_a2a_truncate_no_marker_when_append_marker_false():
    engine = _make_engine({"max_chars": 30})
    payload = "x" * 200
    decision = engine.decide(_nav_ctx(), payload=payload)
    assert decision.metadata["marker_added"] is False


# ---------------------------------------------------------------------------
# mode: suffix
# ---------------------------------------------------------------------------

def test_a2a_truncate_mode_suffix_keeps_end():
    engine = _make_engine({"max_chars": 20, "mode": "suffix"})
    payload = "BEGINNING" + "x" * 100 + "END_OF_PAYLOAD"
    decision = engine.decide(_nav_ctx(), payload=payload)

    assert decision.kind == DecisionKind.MUTATE
    assert decision.mutated_payload == payload[-20:]
    assert "END_OF_PAYLOAD" in decision.mutated_payload
    assert "BEGINNING" not in decision.mutated_payload
    assert decision.metadata["mode"] == "suffix"


def test_a2a_truncate_mode_suffix_with_marker():
    marker = "[DROPPED]..."
    engine = _make_engine({"max_chars": 20, "mode": "suffix", "append_marker": True, "marker": marker})
    payload = "BEGINNING" + "x" * 100 + "END_OF_PAYLOAD"
    decision = engine.decide(_nav_ctx(), payload=payload)

    assert decision.mutated_payload.startswith(marker)
    assert decision.metadata["marker_added"] is True


# ---------------------------------------------------------------------------
# mode: middle_drop
# ---------------------------------------------------------------------------

def test_a2a_truncate_mode_middle_drop_keeps_both_ends():
    engine = _make_engine({"max_chars": 40, "mode": "middle_drop"})
    payload = "START" + "x" * 200 + "END"
    decision = engine.decide(_nav_ctx(), payload=payload)

    assert decision.kind == DecisionKind.MUTATE
    assert "START" in decision.mutated_payload
    assert "END" in decision.mutated_payload
    assert "TRUNCATED" in decision.mutated_payload
    assert decision.metadata["mode"] == "middle_drop"
    assert decision.metadata["marker_added"] is True


def test_a2a_truncate_mode_middle_drop_passes_when_nothing_to_drop():
    """If max_chars covers the whole payload, nothing to drop."""
    engine = _make_engine({"max_chars": 1000, "mode": "middle_drop"})
    payload = "short payload"
    decision = engine.decide(_nav_ctx(), payload=payload)
    assert decision.kind == DecisionKind.PASS
