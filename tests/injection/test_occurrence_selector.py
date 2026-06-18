"""
Tests for numeric occurrence targeting via selector.match_index / selector.occurrence.
"""
import pytest

from llmmas_otel.injection import (
    DecisionKind,
    FaultSpec,
    HookContext,
    HookType,
    SpecFaultEngine,
)
from llmmas_otel.injection.spec import FaultSelector, _resolve_occurrence


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_spec(selector: dict, max_times: int = None) -> FaultSpec:
    lim = {}
    if max_times is not None:
        lim["max_times"] = max_times
    return FaultSpec.from_dict({
        "id": "occ-test",
        "hook": "a2a_send",
        "selector": selector,
        "action": {
            "type": "a2a.hallucinate",
            "params": {"replacement": "HALLUCINATED"},
        },
        "limits": lim,
    })


def _engine(selector: dict, max_times: int = None) -> SpecFaultEngine:
    return SpecFaultEngine(specs=[_make_spec(selector, max_times)])


def _ctx(session_id: str = "sess-1") -> HookContext:
    return HookContext(
        hook_type=HookType.A2A_SEND,
        source_agent_id="Planner",
        session_id=session_id,
    )


PAYLOAD = "some delegation message"


# ---------------------------------------------------------------------------
# _resolve_occurrence unit tests
# ---------------------------------------------------------------------------

def test_resolve_occurrence_named_first():
    assert _resolve_occurrence("first") == 1


def test_resolve_occurrence_named_second():
    assert _resolve_occurrence("second") == 2


def test_resolve_occurrence_named_third():
    assert _resolve_occurrence("third") == 3


def test_resolve_occurrence_integer():
    assert _resolve_occurrence(3) == 3


def test_resolve_occurrence_integer_string():
    assert _resolve_occurrence("5") == 5


def test_resolve_occurrence_semantic_string_raises():
    try:
        _resolve_occurrence("before_first_editor_file")
        assert False, "Expected ValueError"
    except ValueError as exc:
        assert "Semantic" in str(exc) or "Unsupported" in str(exc)


def test_resolve_occurrence_zero_raises():
    try:
        _resolve_occurrence(0)
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_resolve_occurrence_negative_raises():
    try:
        _resolve_occurrence(-1)
        assert False, "Expected ValueError"
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# FaultSelector.from_dict parsing
# ---------------------------------------------------------------------------

def test_selector_match_index_parsed():
    s = FaultSelector.from_dict({"match_index": 2})
    assert s.match_index == 2


def test_selector_occurrence_alias_resolves():
    s = FaultSelector.from_dict({"occurrence": "second"})
    assert s.match_index == 2


def test_selector_match_index_wins_over_occurrence():
    s = FaultSelector.from_dict({"match_index": 3, "occurrence": "first"})
    assert s.match_index == 3


def test_selector_invalid_match_index_raises():
    try:
        FaultSelector.from_dict({"match_index": 0})
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_selector_semantic_occurrence_raises():
    try:
        FaultSelector.from_dict({"occurrence": "last_before_editor"})
        assert False, "Expected ValueError"
    except ValueError as exc:
        assert "Semantic" in str(exc) or "Unsupported" in str(exc)


# ---------------------------------------------------------------------------
# SpecFaultEngine: no match_index — unchanged behavior
# ---------------------------------------------------------------------------

def test_no_match_index_fires_every_time():
    engine = _engine({"source_agent_id": "Planner"})
    ctx = _ctx()
    for _ in range(3):
        assert engine.decide(ctx, payload=PAYLOAD).kind == DecisionKind.MUTATE


# ---------------------------------------------------------------------------
# SpecFaultEngine: match_index=1
# ---------------------------------------------------------------------------

def test_match_index_1_fires_on_first_opportunity():
    engine = _engine({"source_agent_id": "Planner", "match_index": 1})
    ctx = _ctx()
    assert engine.decide(ctx, payload=PAYLOAD).kind == DecisionKind.MUTATE


def test_match_index_1_does_not_fire_on_second_call():
    engine = _engine({"source_agent_id": "Planner", "match_index": 1})
    ctx = _ctx()
    engine.decide(ctx, payload=PAYLOAD)  # fires on 1st
    second = engine.decide(ctx, payload=PAYLOAD)
    assert second.kind == DecisionKind.PASS


# ---------------------------------------------------------------------------
# SpecFaultEngine: match_index=2
# ---------------------------------------------------------------------------

def test_match_index_2_skips_first_opportunity():
    engine = _engine({"source_agent_id": "Planner", "match_index": 2})
    ctx = _ctx()
    first = engine.decide(ctx, payload=PAYLOAD)
    assert first.kind == DecisionKind.PASS


def test_match_index_2_fires_on_second_opportunity():
    engine = _engine({"source_agent_id": "Planner", "match_index": 2})
    ctx = _ctx()
    engine.decide(ctx, payload=PAYLOAD)  # skip — not the 2nd opportunity
    second = engine.decide(ctx, payload=PAYLOAD)
    assert second.kind == DecisionKind.MUTATE


def test_match_index_2_does_not_fire_again_after_second():
    engine = _engine({"source_agent_id": "Planner", "match_index": 2})
    ctx = _ctx()
    engine.decide(ctx, payload=PAYLOAD)
    engine.decide(ctx, payload=PAYLOAD)  # fires here
    third = engine.decide(ctx, payload=PAYLOAD)
    assert third.kind == DecisionKind.PASS


# ---------------------------------------------------------------------------
# Non-matching ordinary selectors do NOT increment opportunity count
# ---------------------------------------------------------------------------

def test_non_matching_selector_does_not_increment_opportunity_count():
    # Only 'Planner' messages match; 'Navigator' messages do not.
    engine = _engine({"source_agent_id": "Planner", "match_index": 1})

    # Non-matching context — should never increment the Planner counter.
    other_ctx = HookContext(
        hook_type=HookType.A2A_SEND,
        source_agent_id="Navigator",
        session_id="sess-1",
    )
    for _ in range(5):
        engine.decide(other_ctx, payload=PAYLOAD)

    # Now the first Planner message should still fire (opportunity ordinal = 1).
    planner_ctx = _ctx("sess-1")
    assert engine.decide(planner_ctx, payload=PAYLOAD).kind == DecisionKind.MUTATE


# ---------------------------------------------------------------------------
# limits.max_times is separate from opportunity count
# ---------------------------------------------------------------------------

def test_max_times_separate_from_opportunity_count():
    """
    With match_index=2, max_times=1:
    - 1st opportunity: ordinal=1, skip (target=2)
    - 2nd opportunity: ordinal=2, fires -> max_times counter = 1
    - 3rd opportunity: ordinal=3, skip (target=2, already past it)
    - 4th opportunity: ordinal=4, skip
    max_times check is irrelevant here because the spec only fires on ordinal==2.
    """
    engine = _engine({"source_agent_id": "Planner", "match_index": 2}, max_times=1)
    ctx = _ctx()

    d1 = engine.decide(ctx, payload=PAYLOAD)
    assert d1.kind == DecisionKind.PASS   # ordinal=1, skip

    d2 = engine.decide(ctx, payload=PAYLOAD)
    assert d2.kind == DecisionKind.MUTATE  # ordinal=2, fires; max_times=1 used

    d3 = engine.decide(ctx, payload=PAYLOAD)
    assert d3.kind == DecisionKind.PASS   # ordinal=3, skip (target=2)


def test_max_times_1_blocks_after_first_fire_without_match_index():
    """Without match_index, max_times=1 blocks after the first fire."""
    engine = _engine({"source_agent_id": "Planner"}, max_times=1)
    ctx = _ctx()

    d1 = engine.decide(ctx, payload=PAYLOAD)
    assert d1.kind == DecisionKind.MUTATE

    d2 = engine.decide(ctx, payload=PAYLOAD)
    assert d2.kind == DecisionKind.PASS


# ---------------------------------------------------------------------------
# occurrence alias variations
# ---------------------------------------------------------------------------

def test_occurrence_first_alias():
    engine = _engine({"source_agent_id": "Planner", "occurrence": "first"})
    ctx = _ctx()
    assert engine.decide(ctx, payload=PAYLOAD).kind == DecisionKind.MUTATE


def test_occurrence_second_alias():
    engine = _engine({"source_agent_id": "Planner", "occurrence": "second"})
    ctx = _ctx()
    engine.decide(ctx, payload=PAYLOAD)  # skip
    assert engine.decide(ctx, payload=PAYLOAD).kind == DecisionKind.MUTATE


def test_occurrence_integer_string():
    """occurrence: 3 (integer, not named)"""
    spec = FaultSpec.from_dict({
        "id": "occ-int-test",
        "hook": "a2a_send",
        "selector": {"source_agent_id": "Planner", "occurrence": 3},
        "action": {"type": "a2a.hallucinate", "params": {"replacement": "X"}},
    })
    engine = SpecFaultEngine(specs=[spec])
    ctx = _ctx()
    engine.decide(ctx, payload=PAYLOAD)  # 1
    engine.decide(ctx, payload=PAYLOAD)  # 2
    d3 = engine.decide(ctx, payload=PAYLOAD)  # 3 -> fire
    assert d3.kind == DecisionKind.MUTATE


# ---------------------------------------------------------------------------
# match_index wins when both present
# ---------------------------------------------------------------------------

def test_match_index_wins_over_occurrence_in_engine():
    spec = FaultSpec.from_dict({
        "id": "both-test",
        "hook": "a2a_send",
        "selector": {"source_agent_id": "Planner", "match_index": 3, "occurrence": "first"},
        "action": {"type": "a2a.hallucinate", "params": {"replacement": "X"}},
    })
    engine = SpecFaultEngine(specs=[spec])
    ctx = _ctx()

    d1 = engine.decide(ctx, payload=PAYLOAD)
    assert d1.kind == DecisionKind.PASS   # ordinal=1, target=3 -> skip

    d2 = engine.decide(ctx, payload=PAYLOAD)
    assert d2.kind == DecisionKind.PASS   # ordinal=2, target=3 -> skip

    d3 = engine.decide(ctx, payload=PAYLOAD)
    assert d3.kind == DecisionKind.MUTATE  # ordinal=3, target=3 -> fire


# ---------------------------------------------------------------------------
# Metadata: match_index and match_ordinal injected
# ---------------------------------------------------------------------------

def test_metadata_includes_match_index_and_ordinal_when_configured():
    engine = _engine({"source_agent_id": "Planner", "match_index": 1})
    ctx = _ctx()
    decision = engine.decide(ctx, payload=PAYLOAD)

    assert decision.metadata["match_index"] == 1
    assert decision.metadata["match_ordinal"] == 1


def test_metadata_match_index_absent_when_not_configured():
    """match_index is omitted from metadata when not configured — avoids None OTel attr."""
    engine = _engine({"source_agent_id": "Planner"})
    ctx = _ctx()
    decision = engine.decide(ctx, payload=PAYLOAD)

    assert "match_index" not in decision.metadata
    assert decision.metadata["match_ordinal"] == 1


def test_metadata_match_ordinal_reflects_actual_opportunity():
    """When match_index=2, the firing decision should show match_ordinal=2."""
    engine = _engine({"source_agent_id": "Planner", "match_index": 2})
    ctx = _ctx()
    engine.decide(ctx, payload=PAYLOAD)  # skip — ordinal=1
    decision = engine.decide(ctx, payload=PAYLOAD)  # fire — ordinal=2

    assert decision.metadata["match_index"] == 2
    assert decision.metadata["match_ordinal"] == 2


def test_metadata_keys_present_when_match_index_configured():
    """Both match_index and match_ordinal appear in metadata when match_index is set."""
    engine = _engine({"source_agent_id": "Planner", "match_index": 1})
    ctx = _ctx()
    decision = engine.decide(ctx, payload=PAYLOAD)
    # Both keys come from the engine layer (not from the a2a.hallucinate branch).
    assert "match_index" in decision.metadata
    assert "match_ordinal" in decision.metadata
