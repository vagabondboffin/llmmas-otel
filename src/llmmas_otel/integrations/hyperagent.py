from __future__ import annotations

import functools
import hashlib
import inspect
import os
import re
import uuid
from types import SimpleNamespace
from dataclasses import dataclass
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Iterable, Mapping, Optional

from opentelemetry.trace.status import Status, StatusCode

from llmmas_otel import semconv
from llmmas_otel import message_store
from llmmas_otel.message_store import enable_message_store
from llmmas_otel.span_factory import default_span_factory


# ---------------------------------------------------------------------------
# Adapter state
# ---------------------------------------------------------------------------

_PATCHED: set[str] = set()

_CURRENT_HYPERAGENT_SESSION_ID: ContextVar[Optional[str]] = ContextVar(
    "llmmas_hyperagent_session_id",
    default=None,
)

_CURRENT_AGENT_NAME: ContextVar[Optional[str]] = ContextVar(
    "llmmas_hyperagent_agent_name",
    default=None,
)

_STEP_COUNTERS: defaultdict[tuple[str, str], int] = defaultdict(int)

_SEGMENT_COUNTERS: defaultdict[tuple[str, str], int] = defaultdict(int)
_SEGMENT_ORDER_COUNTERS: defaultdict[str, int] = defaultdict(int)

_PENDING_DELEGATIONS: dict[str, dict[str, Any]] = {}

OUTER_CHILD_AGENTS = {"Navigator", "Editor", "Executor"}

OUTER_MANAGER_NAMES = {
    "hyperagent",
    "GroupChatManager",
    "group_chat_manager",
}

INNER_MANAGER_TO_PARENT = {
    "Navigator Manager": "Navigator",
    "Editor Manager": "Editor",
    "Executor Manager": "Executor",
}

INNER_AGENT_PARENT = {
    "Inner-Navigator-Assistant": "Navigator",
    "Navigator Interpreter": "Navigator",
    "Inner-Editor-Assistant": "Editor",
    "Editor Interpreter": "Editor",
    "Inner-Executor-Assistant": "Executor",
    "Executor Interpreter": "Executor",
}

_OPENAI_MESSAGE_NAME_PATTERN = re.compile(r"^[^\s<|\\/>]+$")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def instrument_hyperagent(
    *,
    enable_messages: bool = True,
    message_store_path: Optional[str] = None,
    patch_autogen: bool = True,
    patch_hyperagent_tools: bool = True,
    patch_executors: bool = True,
    patch_llm_calls: bool = True,
) -> None:
    """
    Runtime instrumentation adapter for HyperAgent.

    Critical runtime-fault invariant:

    - A2A faults are enforced at AutoGen ConversableAgent.send(...), before
      AutoGen prints, stores, and delivers the message.
    - A2A receive is kept as a safety layer inside generate_reply(...), where
      the receiver's incoming messages can still be rewritten before the agent
      uses them.
    - LLM faults are enforced at AutoGen OpenAIWrapper.create(...), before the
      provider API call.
    - Tool faults are enforced both at direct HyperAgent tool _run(...) calls
      and at HyperAgent's Jupyter/Docker code-execution boundary.
    """
    if enable_messages:
        path = (
            message_store_path
            or os.environ.get("LLMMAS_OTEL_MESSAGE_STORE")
            or os.environ.get("HYPERAGENT_OTEL_MESSAGE_STORE")
            or "outputs/llmmas_otel/hyperagent_messages.jsonl"
        )
        enable_message_store(path)

    _patch_hyperagent_init()
    _patch_hyperagent_query_codebase()

    if patch_autogen:
        _patch_autogen_agent_replies()

    if patch_executors:
        _patch_code_executors()

    if patch_hyperagent_tools:
        _patch_hyperagent_tool_runs()

    if patch_llm_calls:
        _patch_autogen_llm_calls()


install = instrument_hyperagent


# ---------------------------------------------------------------------------
# Layer 0: HyperAgent setup boundary
# ---------------------------------------------------------------------------

def _patch_hyperagent_init() -> None:
    try:
        from hyperagent.pilot import HyperAgent
    except Exception:
        return

    key = "hyperagent.pilot.HyperAgent.__init__"
    if key in _PATCHED:
        return

    original = HyperAgent.__init__

    @functools.wraps(original)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        if message_store.current_session_id():
            token = _CURRENT_AGENT_NAME.set("System")
            try:
                with _enter_all(_setup_contexts()):
                    return original(self, *args, **kwargs)
            finally:
                _CURRENT_AGENT_NAME.reset(token)

        return original(self, *args, **kwargs)

    HyperAgent.__init__ = wrapped
    _PATCHED.add(key)


def _patch_hyperagent_query_codebase() -> None:
    try:
        from hyperagent.pilot import HyperAgent
    except Exception:
        return

    key = "hyperagent.pilot.HyperAgent.query_codebase"
    if key in _PATCHED:
        return

    original = HyperAgent.query_codebase

    @functools.wraps(original)
    def wrapped(self: Any, query: str, *args: Any, **kwargs: Any) -> Any:
        existing_session_id = message_store.current_session_id()

        if existing_session_id:
            session_cm = _null_cm()
            session_id = existing_session_id
        else:
            session_id = _make_session_id(self, query)
            session_cm = default_span_factory.session(
                session_id=session_id,
                name=f"Task {_infer_task_id(self, query)}",
                task_id=_infer_task_id(self, query),
                framework="autogen",
                system="hyperagent",
                adapter="llmmas_otel.integrations.hyperagent",
                metadata={
                    "benchmark": "direct_query",
                    "dataset": "direct_query",
                    "repo_path": getattr(self, "repo_path", None),
                    "repo_dir": getattr(self, "repo_dir", None),
                    "language": getattr(self, "language", None),
                    "verbose": getattr(self, "verbose", None),
                    "query_sha256": _sha256(query),
                },
            )

        token = _CURRENT_HYPERAGENT_SESSION_ID.set(session_id)

        try:
            with session_cm:
                return original(self, query, *args, **kwargs)
        finally:
            _CURRENT_HYPERAGENT_SESSION_ID.reset(token)

    HyperAgent.query_codebase = wrapped
    _PATCHED.add(key)


# ---------------------------------------------------------------------------
# Layer 2: AutoGen A2A send/receive, agent steps, delegations, inner chats
# ---------------------------------------------------------------------------

def _patch_autogen_agent_replies() -> None:
    try:
        from autogen import ConversableAgent
    except Exception:
        return

    # This is the real A2A runtime boundary.
    _patch_class_method_once(
        ConversableAgent,
        "send",
        _make_send_wrapper,
        patch_key="autogen.ConversableAgent.send.runtime_a2a",
        only_if_defined_on_class=False,
    )

    # Keep generate_reply for workflow/agent_step hierarchy and receive-side
    # safety rewriting. It no longer creates A2A send spans.
    _patch_class_method_once(
        ConversableAgent,
        "generate_reply",
        _make_generate_reply_wrapper,
        patch_key="autogen.ConversableAgent.generate_reply",
        only_if_defined_on_class=False,
    )

    try:
        from autogen.agentchat.contrib.society_of_mind_agent import SocietyOfMindAgent

        _patch_class_method_once(
            SocietyOfMindAgent,
            "generate_reply",
            _make_generate_reply_wrapper,
            patch_key="autogen.SocietyOfMindAgent.generate_reply",
            only_if_defined_on_class=True,
        )
    except Exception:
        pass


def _make_send_wrapper(original: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(original)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        message, recipient, rest_args, runtime_kwargs = _extract_send_call(args, kwargs)

        if recipient is None:
            return original(self, *args, **kwargs)

        source_agent = _agent_name(self)
        actual_target_agent = _agent_name(recipient)

        if _is_manager_name(source_agent):
            return original(self, *args, **kwargs)

        message_body = _content_from_message(message)
        semantic_target = _infer_semantic_send_target(
            source_agent=source_agent,
            actual_target_agent=actual_target_agent,
            message_body=message_body,
        )

        if not semantic_target or semantic_target == source_agent:
            return original(self, *args, **kwargs)

        effective_body = message_body
        decision = None

        with default_span_factory.a2a_send(
            source_agent_id=source_agent,
            target_agent_id=semantic_target,
            edge_id=f"{source_agent}->{semantic_target}",
            message_id=_make_message_id(source_agent, semantic_target, message_body),
            channel="autogen",
            message_body=message_body,
            route_via=_route_via_for_send(actual_target_agent),
            message_kind=_infer_message_kind(message_body),
            propagate_context=False,
        ) as ctx:
            decision = ctx.decision
            effective_body = ctx.effective_body

        # Runtime DROP: do not print/store/deliver.
        if _decision_is_kind(decision, "DROP"):
            return None

        # Runtime MUTATE: replace message before AutoGen prints/stores/delivers.
        if effective_body is not None and effective_body != message_body:
            message = _replace_message_content(message, effective_body)

        # Safety handoff for SocietyOfMindAgent child generate_reply(...).
        if source_agent == "Planner" and semantic_target in OUTER_CHILD_AGENTS:
            _set_pending_delegation(
                from_agent="Planner",
                to_agent=semantic_target,
                goal=effective_body or "",
            )

        return _call_original_send(
            original,
            self,
            message,
            recipient,
            rest_args,
            runtime_kwargs,
        )

    return wrapped


def _extract_send_call(
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> tuple[Any, Any, tuple[Any, ...], dict[str, Any]]:
    runtime_kwargs = dict(kwargs)

    if len(args) >= 2:
        return args[0], args[1], args[2:], runtime_kwargs

    if len(args) == 1:
        message = args[0]
        recipient = runtime_kwargs.pop("recipient", None)
        return message, recipient, (), runtime_kwargs

    message = runtime_kwargs.pop("message", None)
    recipient = runtime_kwargs.pop("recipient", None)
    return message, recipient, (), runtime_kwargs


def _call_original_send(
    original: Callable[..., Any],
    sender: Any,
    message: Any,
    recipient: Any,
    rest_args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> Any:
    return original(sender, message, recipient, *rest_args, **dict(kwargs))


def _route_via_for_send(actual_target_agent: str) -> str:
    if _is_manager_name(actual_target_agent):
        return "AutoGen GroupChatManager"
    return "AutoGen direct send"


def _content_from_message(message: Any) -> Optional[str]:
    if message is None:
        return None
    if isinstance(message, str):
        return message
    if isinstance(message, Mapping):
        content = message.get("content")
        return _safe_str(content) if content is not None else None
    return _safe_str(message)


def _replace_message_content(message: Any, new_content: str) -> Any:
    if isinstance(message, Mapping):
        copied = dict(message)
        copied["content"] = new_content
        return copied
    if isinstance(message, str) or message is None:
        return new_content
    return new_content


def _infer_semantic_send_target(
    *,
    source_agent: str,
    actual_target_agent: str,
    message_body: Optional[str],
) -> Optional[str]:
    if _is_outer_manager(actual_target_agent):
        if source_agent == "Admin":
            return "Planner"
        if source_agent == "Planner":
            return _infer_planner_delegate(message_body or "") or "Admin"
        if source_agent in OUTER_CHILD_AGENTS:
            return "Planner"
        return actual_target_agent

    if actual_target_agent in INNER_MANAGER_TO_PARENT:
        parent = INNER_MANAGER_TO_PARENT[actual_target_agent]
        assistant = f"Inner-{parent}-Assistant"
        interpreter = f"{parent} Interpreter"
        if source_agent == assistant:
            return interpreter
        if source_agent == interpreter:
            return assistant
        return actual_target_agent

    return actual_target_agent


def _make_generate_reply_wrapper(original: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(original)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        agent_name = _agent_name(self)

        if _is_outer_manager(agent_name):
            return original(self, *args, **kwargs)

        if agent_name in INNER_MANAGER_TO_PARENT:
            parent_agent = INNER_MANAGER_TO_PARENT[agent_name]
            with default_span_factory.workflow(
                name=f"{parent_agent} inner chat",
                kind="inner_chat",
                origin="AutoGen inner GroupChatManager",
                metadata={
                    "manager": agent_name,
                    "parent_agent": parent_agent,
                    "group_chat.name": "hyperagent",
                    "group_chat.manager": "AutoGen GroupChatManager",
                },
            ):
                return original(self, *args, **kwargs)

        source_agent = _infer_source_agent_for_reply(agent_name, args, kwargs)
        message_body = _infer_last_message_content(args, kwargs)

        segment_contexts: list[Any] = []
        receive_context: Optional[Any] = None
        delegation_context: Optional[Any] = None

        if agent_name == "Planner":
            segment_contexts.append(_planner_segment_context())
        elif agent_name in OUTER_CHILD_AGENTS:
            segment_contexts.append(_child_segment_context(agent_name))

        pending = _peek_pending_delegation(agent_name)
        if agent_name in OUTER_CHILD_AGENTS and pending is not None:
            source_agent = pending["from_agent"]
            pending_goal = pending.get("goal")
            if pending_goal is not None:
                message_body = pending_goal
                args, kwargs = _replace_last_message_content_in_call(
                    args,
                    kwargs,
                    pending_goal,
                )

        inner_parent = INNER_AGENT_PARENT.get(agent_name)
        step_index = _next_step_index(agent_name)

        agent_step_context = default_span_factory.agent_step(
            agent_id=agent_name,
            step_index=step_index,
            agent_role=_infer_agent_role(agent_name),
            agent_impl=type(self).__name__,
            parent_agent_id=inner_parent,
            step_kind="reply",
            metadata={
                "group_chat.name": "hyperagent",
                "group_chat.manager": "AutoGen GroupChatManager",
            },
        )

        if source_agent and source_agent != agent_name and not _is_manager_name(source_agent):
            receive_context = _a2a_receive_context(
                source_agent_id=source_agent,
                target_agent_id=agent_name,
                edge_id=f"{source_agent}->{agent_name}",
                message_id=_make_message_id(source_agent, agent_name, message_body),
                channel="autogen",
                message_body=message_body,
                route_via="AutoGen GroupChatManager",
                message_kind=_infer_message_kind(message_body),
            )

        if agent_name in OUTER_CHILD_AGENTS:
            delegation_context = _consume_delegation_context(agent_name)

        token = _CURRENT_AGENT_NAME.set(agent_name)

        try:
            with _enter_all([*segment_contexts, agent_step_context]):
                if receive_context is not None:
                    with receive_context:
                        receive_decision = default_span_factory.current_a2a_receive_decision()
                        receive_action = _apply_a2a_receive_decision_to_runtime_args(
                            decision=receive_decision,
                            args=args,
                            kwargs=kwargs,
                        )
                        if receive_action.drop:
                            return None
                        args, kwargs = receive_action.args, receive_action.kwargs

                if delegation_context is not None:
                    with delegation_context:
                        pass

                return original(self, *args, **kwargs)

        except Exception as exc:
            try:
                from opentelemetry import trace

                span = trace.get_current_span()
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, str(exc)))
            except Exception:
                pass
            raise

        finally:
            _CURRENT_AGENT_NAME.reset(token)

    return wrapped


@dataclass(frozen=True)
class _RuntimeA2AReceiveAction:
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    drop: bool = False


def _apply_a2a_receive_decision_to_runtime_args(
    *,
    decision: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> _RuntimeA2AReceiveAction:
    copied_kwargs = dict(kwargs)

    if decision is None:
        return _RuntimeA2AReceiveAction(args=args, kwargs=copied_kwargs)

    if _decision_is_kind(decision, "DROP"):
        return _RuntimeA2AReceiveAction(args=args, kwargs=copied_kwargs, drop=True)

    if _decision_is_kind(decision, "MUTATE") and getattr(decision, "mutated_payload", None) is not None:
        new_args, new_kwargs = _replace_last_message_content_in_call(
            args,
            copied_kwargs,
            decision.mutated_payload,
        )
        return _RuntimeA2AReceiveAction(args=new_args, kwargs=new_kwargs)

    return _RuntimeA2AReceiveAction(args=args, kwargs=copied_kwargs)


def _replace_last_message_content_in_call(
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    new_content: str,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    copied_kwargs = dict(kwargs)

    if isinstance(copied_kwargs.get("messages"), list):
        copied_kwargs["messages"] = _replace_last_message_content(
            copied_kwargs["messages"],
            new_content,
        )
        return args, copied_kwargs

    if args and isinstance(args[0], list):
        new_args = (_replace_last_message_content(args[0], new_content),) + args[1:]
        return new_args, copied_kwargs

    return args, copied_kwargs


def _replace_last_message_content(messages: Any, new_content: str) -> Any:
    if not isinstance(messages, list) or not messages:
        return messages

    copied = list(messages)
    last = copied[-1]

    if isinstance(last, Mapping):
        new_last = dict(last)
        new_last["content"] = new_content
        copied[-1] = new_last
    else:
        copied[-1] = new_content

    return copied


def _decision_is_kind(decision: Any, kind_name: str) -> bool:
    if decision is None:
        return False

    kind = getattr(decision, "kind", None)

    return (
        getattr(kind, "name", None) == kind_name
        or getattr(kind, "value", None) == kind_name.lower()
        or getattr(kind, "value", None) == kind_name
        or str(kind).endswith(f".{kind_name}")
    )


# ---------------------------------------------------------------------------
# Pending delegation handling
# ---------------------------------------------------------------------------

def _session_key() -> str:
    return (
        message_store.current_session_id()
        or _CURRENT_HYPERAGENT_SESSION_ID.get()
        or "no-session"
    )


def _set_pending_delegation(*, from_agent: str, to_agent: str, goal: str) -> None:
    _PENDING_DELEGATIONS[_session_key()] = {
        "delegation_id": f"delegation-{uuid.uuid4().hex[:12]}",
        "from_agent": from_agent,
        "to_agent": to_agent,
        "goal": goal,
    }


def _peek_pending_delegation(agent_name: str) -> Optional[dict[str, Any]]:
    pending = _PENDING_DELEGATIONS.get(_session_key())
    if pending and pending.get("to_agent") == agent_name:
        return pending
    return None


def _consume_delegation_context(agent_name: str) -> Optional[Any]:
    pending = _peek_pending_delegation(agent_name)
    if pending is None:
        return None

    _PENDING_DELEGATIONS.pop(_session_key(), None)

    return default_span_factory.delegation(
        from_agent_id=pending["from_agent"],
        to_agent_id=pending["to_agent"],
        delegation_id=pending["delegation_id"],
        kind="subtask",
        via="AutoGen GroupChatManager",
        goal=pending.get("goal"),
        metadata={
            "selection_rule": "Planner reply mentions child agent name",
        },
    )


# ---------------------------------------------------------------------------
# Layer 3: execution environments and tools
# ---------------------------------------------------------------------------

def _patch_code_executors() -> None:
    try:
        from hyperagent import build

        for cls_name in ("EICE", "DCLCE"):
            cls = getattr(build, cls_name, None)
            if cls is not None:
                _patch_class_method_once(
                    cls,
                    "execute_code_blocks",
                    _make_execute_code_blocks_wrapper,
                    patch_key=f"hyperagent.build.{cls_name}.execute_code_blocks",
                    only_if_defined_on_class=False,
                )
    except Exception:
        pass


def _make_execute_code_blocks_wrapper(original: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(original)
    def wrapped(self: Any, code_blocks: Any, *args: Any, **kwargs: Any) -> Any:
        code_text = _code_blocks_to_text(code_blocks)
        executor_kind = _infer_executor_kind(self)
        tool_invocations = _extract_tool_invocations_from_code(code_text)
        action_name = _execution_action_name(
            executor_kind=executor_kind,
            code_text=code_text,
            tool_invocations=tool_invocations,
        )

        if _CURRENT_AGENT_NAME.get() is not None:
            return _execute_code_as_tool_operation(
                original=original,
                executor=self,
                code_blocks=code_blocks,
                args=args,
                kwargs=kwargs,
                code_text=code_text,
                executor_kind=executor_kind,
                action_name=action_name,
                tool_invocations=tool_invocations,
            )

        with default_span_factory.environment_action(
            name=action_name,
            kind=executor_kind,
            input_text=code_text,
            record_input=True,
            metadata={
                "executor_class": type(self).__name__,
                "num_code_blocks": len(code_blocks) if hasattr(code_blocks, "__len__") else None,
                "current_agent": _CURRENT_AGENT_NAME.get(),
                "semantic_action": action_name,
            },
        ) as ctx:
            try:
                result = original(self, code_blocks, *args, **kwargs)
                _annotate_execution_result(ctx.span, result)
                return result
            except Exception as exc:
                ctx.span.record_exception(exc)
                ctx.span.set_status(Status(StatusCode.ERROR, str(exc)))
                raise

    return wrapped


def _patch_hyperagent_tool_runs() -> None:
    module_names = [
        "hyperagent.tools.tools",
        "hyperagent.tools.gen_tools",
        "hyperagent.tools.nav_tools",
    ]

    for module_name in module_names:
        try:
            module = __import__(module_name, fromlist=["*"])
        except Exception:
            continue

        for _, obj in inspect.getmembers(module, inspect.isclass):
            if obj.__module__ != module.__name__:
                continue
            if hasattr(obj, "_run"):
                _patch_class_method_once(
                    obj,
                    "_run",
                    _make_tool_run_wrapper,
                    patch_key=f"{module_name}.{obj.__name__}._run",
                    only_if_defined_on_class=True,
                )


def _make_tool_run_wrapper(original: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(original)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        tool_name = getattr(self, "name", None) or type(self).__name__
        input_text = _tool_args_to_text(args, kwargs)

        with default_span_factory.tool_call(
            tool_name=str(tool_name),
            tool_call_id=f"toolcall-{uuid.uuid4().hex[:12]}",
            tool_type=type(self).__name__,
            tool_args=input_text,
            record_args=True,
        ) as ctx:
            try:
                ctx.span.update_name(f"llmmas.tool_call {tool_name}")
            except Exception:
                pass

            ctx.span.set_attribute("llmmas.tool.class", type(self).__name__)
            current_agent = _CURRENT_AGENT_NAME.get()
            if current_agent is not None:
                ctx.span.set_attribute("llmmas.agent.id", current_agent)

            try:
                runtime_args, runtime_kwargs = _apply_tool_call_decision_before_call(
                    ctx,
                    args,
                    kwargs,
                )
                result = original(self, *runtime_args, **runtime_kwargs)
                _annotate_tool_direct_result(ctx.span, result)
                return result
            except _InjectedReturn as injected:
                _annotate_tool_direct_result(ctx.span, injected.value)
                return injected.value
            except Exception as exc:
                ctx.span.record_exception(exc)
                ctx.span.set_status(Status(StatusCode.ERROR, str(exc)))
                raise

    return wrapped


class _InjectedReturn(Exception):
    def __init__(self, value: Any) -> None:
        super().__init__("injected return")
        self.value = value


def _apply_tool_call_decision_before_call(
    ctx: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    decision = getattr(ctx, "decision", None)
    copied_kwargs = dict(kwargs)

    if decision is None:
        return args, copied_kwargs

    if _decision_is_kind(decision, "MUTATE_INPUT"):
        mutator = getattr(decision, "return_value", None)
        if callable(mutator):
            return mutator(args, copied_kwargs)
        return args, copied_kwargs

    if _decision_is_kind(decision, "RAISE"):
        raise getattr(decision, "raise_exception", None) or RuntimeError("Injected tool error")

    if _decision_is_kind(decision, "RETURN"):
        raise _InjectedReturn(getattr(decision, "return_value", None))

    return args, copied_kwargs


def _annotate_tool_direct_result(span: Any, result: Any) -> None:
    result_text = _safe_str(result)
    span.set_attribute(
        semconv.ATTR_TOOL_RESULT_PREVIEW,
        result_text[:500],
    )
    span.set_attribute(
        semconv.ATTR_TOOL_RESULT_SHA256,
        _sha256(result_text),
    )


def _execute_code_as_tool_operation(
    *,
    original: Callable[..., Any],
    executor: Any,
    code_blocks: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    code_text: str,
    executor_kind: str,
    action_name: str,
    tool_invocations: list[dict[str, Any]],
) -> Any:
    tool_name = _tool_operation_name(
        executor_kind=executor_kind,
        action_name=action_name,
        tool_invocations=tool_invocations,
    )
    tool_type = _tool_operation_type(
        executor_kind=executor_kind,
        action_name=action_name,
        tool_invocations=tool_invocations,
    )

    with default_span_factory.tool_call(
        tool_name=tool_name,
        tool_call_id=f"toolcall-{uuid.uuid4().hex[:12]}",
        tool_type=tool_type,
        tool_args=code_text,
        record_args=True,
    ) as ctx:
        try:
            ctx.span.update_name(f"llmmas.tool_call {tool_name}")
        except Exception:
            pass

        ctx.span.set_attribute("llmmas.tool.executor_kind", executor_kind)
        ctx.span.set_attribute("llmmas.tool.executor_class", type(executor).__name__)
        ctx.span.set_attribute("llmmas.tool.semantic_action", action_name)
        ctx.span.set_attribute("llmmas.tool.invocation.count", len(tool_invocations))
        ctx.span.set_attribute(
            "llmmas.tool.invocation.names",
            ",".join(sorted({item["tool_name"] for item in tool_invocations})),
        )
        ctx.span.set_attribute(
            "llmmas.tool.invocation.variables",
            ",".join(sorted({item["variable_name"] for item in tool_invocations})),
        )

        current_agent = _CURRENT_AGENT_NAME.get()
        if current_agent is not None:
            ctx.span.set_attribute("llmmas.agent.id", current_agent)

        if tool_invocations:
            first = tool_invocations[0]
            ctx.span.set_attribute("llmmas.tool.variable_name", first.get("variable_name", ""))
            if first.get("line") is not None:
                ctx.span.set_attribute("llmmas.tool.source.line", int(first["line"]))

        try:
            runtime_args, runtime_kwargs = _apply_tool_call_decision_before_call(
                ctx,
                args,
                kwargs,
            )
            result = original(executor, code_blocks, *runtime_args, **runtime_kwargs)
            _annotate_tool_execution_result(ctx.span, result)
            return result
        except _InjectedReturn as injected:
            result = _make_injected_code_result(injected.value)
            _annotate_tool_execution_result(ctx.span, result)
            return result
        except Exception as exc:
            ctx.span.record_exception(exc)
            ctx.span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise


def _make_injected_code_result(value: Any, *, exit_code: int = 0) -> Any:
    output = _safe_str(value)

    try:
        from autogen.coding.base import CommandLineCodeResult

        return CommandLineCodeResult(exit_code=exit_code, output=output, code_file=None)
    except Exception:
        pass

    try:
        from autogen.coding import CommandLineCodeResult

        return CommandLineCodeResult(exit_code=exit_code, output=output, code_file=None)
    except Exception:
        pass

    return SimpleNamespace(exit_code=exit_code, output=output, code_file=None)


def _tool_operation_name(
    *,
    executor_kind: str,
    action_name: str,
    tool_invocations: list[dict[str, Any]],
) -> str:
    if tool_invocations:
        return _short_tool_list([item["tool_name"] for item in tool_invocations])
    if action_name == "initialize_tool_environment":
        return "initialize_tool_environment"
    return action_name or executor_kind


def _tool_operation_type(
    *,
    executor_kind: str,
    action_name: str,
    tool_invocations: list[dict[str, Any]],
) -> str:
    if tool_invocations:
        return "hyperagent_tool"
    if action_name == "initialize_tool_environment":
        return "system_setup"
    if executor_kind == "docker_exec":
        return "docker_exec"
    if executor_kind == "jupyter_exec":
        return "python_exec"
    return executor_kind


def _annotate_tool_execution_result(span: Any, result: Any) -> None:
    exit_code = getattr(result, "exit_code", None)
    output = getattr(result, "output", None)
    code_file = getattr(result, "code_file", None)

    if exit_code is not None:
        span.set_attribute("llmmas.tool.exit_code", int(exit_code))
        if int(exit_code) != 0:
            span.set_status(Status(StatusCode.ERROR, f"exit_code={exit_code}"))

    if output is not None:
        output_text = _safe_str(output)
        span.set_attribute(semconv.ATTR_TOOL_RESULT_PREVIEW, output_text[:500])
        span.set_attribute(semconv.ATTR_TOOL_RESULT_SHA256, _sha256(output_text))

    if code_file is not None:
        span.set_attribute("llmmas.tool.code_file", _safe_str(code_file))


# ---------------------------------------------------------------------------
# Layer 4: LLM calls
# ---------------------------------------------------------------------------

def _patch_autogen_llm_calls() -> None:
    traced_targets = [
        ("autogen.oai.client", "OpenAIWrapper", "create"),
    ]

    for module_name, class_name, method_name in traced_targets:
        try:
            module = __import__(module_name, fromlist=[class_name])
            cls = getattr(module, class_name)
        except Exception:
            continue

        _patch_class_method_once(
            cls,
            method_name,
            _make_llm_create_wrapper,
            patch_key=f"{module_name}.{class_name}.{method_name}",
            only_if_defined_on_class=False,
        )

    sanitizer_targets = [
        ("autogen.oai.client", "OpenAIClient", "create"),
        ("autogen.oai.client", "AzureOpenAIClient", "create"),
    ]

    for module_name, class_name, method_name in sanitizer_targets:
        try:
            module = __import__(module_name, fromlist=[class_name])
            cls = getattr(module, class_name)
        except Exception:
            continue

        _patch_class_method_once(
            cls,
            method_name,
            _make_low_level_client_create_sanitizer_wrapper,
            patch_key=f"{module_name}.{class_name}.{method_name}.sanitize_only",
            only_if_defined_on_class=False,
        )


def _make_llm_create_wrapper(original: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(original)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        sanitized_args, sanitized_kwargs = _sanitize_autogen_openai_create_payload(args, kwargs)

        model = _infer_llm_model(sanitized_args, sanitized_kwargs, self)
        provider = _infer_llm_provider(sanitized_args, sanitized_kwargs, self)
        input_text = _infer_llm_input(sanitized_args, sanitized_kwargs)

        with default_span_factory.llm_call(
            provider_name=provider,
            model=model,
            operation_name="inference",
            input_text=input_text,
            record_input=True,
            agent_id=_CURRENT_AGENT_NAME.get(),
            metadata={
                "client_class": type(self).__name__,
                "openai_message_names_sanitized": True,
            },
        ) as ctx:
            try:
                dec = default_span_factory.current_llm_call_decision()

                if dec is not None:
                    if _decision_is_kind(dec, "MUTATE_INPUT"):
                        mutator = getattr(dec, "return_value", None)
                        if callable(mutator):
                            try:
                                sanitized_args, sanitized_kwargs = mutator(
                                    sanitized_args,
                                    sanitized_kwargs,
                                )
                                mutated_input_text = _infer_llm_input(
                                    sanitized_args,
                                    sanitized_kwargs,
                                )
                                if mutated_input_text is not None:
                                    ctx.span.set_attribute(
                                        "llmmas.llm.input.effective_preview",
                                        mutated_input_text[:500],
                                    )
                                    ctx.span.set_attribute(
                                        "llmmas.llm.input.effective_sha256",
                                        _sha256(mutated_input_text),
                                    )
                            except Exception as _e:
                                ctx.span.set_attribute(
                                    "llmmas.fault.error",
                                    f"mutator_failed: {_e}",
                                )

                    elif _decision_is_kind(dec, "RAISE"):
                        exc = getattr(dec, "raise_exception", None) or RuntimeError(
                            "Injected LLM error"
                        )
                        ctx.span.record_exception(exc)
                        ctx.span.set_status(Status(StatusCode.ERROR, str(exc)))
                        raise exc

                    elif _decision_is_kind(dec, "RETURN"):
                        dec_meta = getattr(dec, "metadata", {}) or {}
                        replacement_mode = dec_meta.get("replacement_mode", "response_object")

                        if replacement_mode == "content_only":
                            real_result = original(self, *sanitized_args, **sanitized_kwargs)
                            injected_content = getattr(dec, "return_value", None)
                            try:
                                effective_result = _replace_llm_response_content(
                                    real_result, injected_content
                                )
                                effective_output = _infer_llm_output(effective_result)
                                ctx.span.set_attribute(
                                    "llmmas.fault.malformed_response.replacement_mode",
                                    "content_only",
                                )
                                ctx.span.set_attribute(
                                    "llmmas.fault.malformed_response.strategy",
                                    dec_meta.get("strategy", "malformed_assistant_content"),
                                )
                                ctx.span.set_attribute(
                                    "llmmas.fault.malformed_response.content_replaced",
                                    True,
                                )
                                if effective_output is not None:
                                    ctx.span.set_attribute(
                                        "llmmas.fault.malformed_response.effective_output_sha256",
                                        _sha256(effective_output),
                                    )
                                    ctx.span.set_attribute(
                                        semconv.ATTR_LLM_OUTPUT_PREVIEW,
                                        effective_output[:500],
                                    )
                                    ctx.span.set_attribute(
                                        semconv.ATTR_LLM_OUTPUT_SHA256,
                                        _sha256(effective_output),
                                    )
                                return effective_result
                            except RuntimeError as _replace_err:
                                ctx.span.set_attribute(
                                    "llmmas.fault.error",
                                    f"content_only_replace_failed: {_replace_err}",
                                )
                                ctx.span.set_attribute(
                                    "llmmas.fault.malformed_response.content_replaced",
                                    False,
                                )
                                return real_result

                        # replacement_mode == "response_object": legacy raw-value return
                        result = getattr(dec, "return_value", None)
                        output_text = _infer_llm_output(result)
                        if output_text is not None:
                            ctx.span.set_attribute(
                                semconv.ATTR_LLM_OUTPUT_PREVIEW,
                                output_text[:500],
                            )
                            ctx.span.set_attribute(
                                semconv.ATTR_LLM_OUTPUT_SHA256,
                                _sha256(output_text),
                            )
                        return result

                result = original(self, *sanitized_args, **sanitized_kwargs)

                # F07: post-LLM response substitution. For this fault type the
                # decision return_value is a response postprocessor, not an
                # input mutator and not a replacement response object.
                try:
                    dec_after = default_span_factory.current_llm_call_decision()
                    if dec_after is not None and getattr(dec_after, "fault_type", None) == "llm.response_substitute" and callable(getattr(dec_after, "return_value", None)):
                        before_output = _infer_llm_output(result)
                        result = dec_after.return_value(result)
                        after_output = _infer_llm_output(result)
                        if before_output is not None and after_output is not None and before_output != after_output:
                            ctx.span.set_attribute("llmmas.llm.output.original_sha256", _sha256(before_output))
                            ctx.span.set_attribute("llmmas.llm.output.effective_sha256", _sha256(after_output))
                            ctx.span.set_attribute("llmmas.llm.output.substituted", True)
                except Exception as _e:
                    ctx.span.set_attribute("llmmas.fault.error", f"response_postprocessor_failed: {_e}")

                output_text = _infer_llm_output(result)
                if output_text is not None:
                    ctx.span.set_attribute(semconv.ATTR_LLM_OUTPUT_PREVIEW, output_text[:500])
                    ctx.span.set_attribute(semconv.ATTR_LLM_OUTPUT_SHA256, _sha256(output_text))
                return result
            except Exception as exc:
                ctx.span.record_exception(exc)
                ctx.span.set_status(Status(StatusCode.ERROR, str(exc)))
                raise

    return wrapped


def _make_low_level_client_create_sanitizer_wrapper(
    original: Callable[..., Any],
) -> Callable[..., Any]:
    @functools.wraps(original)
    def wrapped(self: Any, params: Any, *args: Any, **kwargs: Any) -> Any:
        sanitized_params = _sanitize_openai_payload_object(params)
        return original(self, sanitized_params, *args, **kwargs)

    return wrapped


def _sanitize_autogen_openai_create_payload(
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    new_args = tuple(_sanitize_openai_payload_object(arg) for arg in args)
    new_kwargs = {key: _sanitize_openai_payload_object(value) for key, value in dict(kwargs).items()}
    return new_args, new_kwargs


def _sanitize_openai_payload_object(value: Any) -> Any:
    if isinstance(value, Mapping):
        copied = dict(value)

        if "messages" in copied:
            copied["messages"] = _sanitize_messages(copied["messages"])

        for key, item in list(copied.items()):
            if key != "messages" and isinstance(item, (Mapping, list, tuple)):
                copied[key] = _sanitize_openai_payload_object(item)

        return copied

    if isinstance(value, list):
        return [_sanitize_openai_payload_object(item) for item in value]

    if isinstance(value, tuple):
        return tuple(_sanitize_openai_payload_object(item) for item in value)

    return value


def _sanitize_messages(messages: Any) -> Any:
    if not isinstance(messages, list):
        return messages

    sanitized = []
    for message in messages:
        if not isinstance(message, Mapping):
            sanitized.append(message)
            continue

        copied = dict(message)
        name = copied.get("name")
        if name is not None:
            safe_name = _sanitize_openai_message_name(str(name))
            if safe_name:
                copied["name"] = safe_name
            else:
                copied.pop("name", None)

        sanitized.append(copied)

    return sanitized


def _sanitize_openai_message_name(name: str) -> str:
    safe = name.strip()
    safe = re.sub(r"[\s<|\\/>]+", "_", safe)
    safe = re.sub(r"_+", "_", safe).strip("_")

    if not safe:
        return ""

    if not _OPENAI_MESSAGE_NAME_PATTERN.match(safe):
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", safe)
        safe = re.sub(r"_+", "_", safe).strip("_")

    return safe[:64]


# ---------------------------------------------------------------------------
# Artifact helper called from HyperAgent main.py
# ---------------------------------------------------------------------------

def record_patch_artifact(
    *,
    patch: str,
    instance_id: Optional[str] = None,
    path: Optional[str] = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> None:
    name = f"{instance_id}.patch" if instance_id else "patch"

    with _output_segment_context():
        with default_span_factory.artifact(
            kind="patch",
            name=name,
            path=path,
            content=patch,
            metadata={
                "instance_id": instance_id,
                "patch_empty": not bool((patch or "").strip()),
                **dict(metadata or {}),
            },
        ):
            pass


# ---------------------------------------------------------------------------
# Semantic segment helpers
# ---------------------------------------------------------------------------

def _next_segment_order() -> int:
    session_id = _session_key()
    value = _SEGMENT_ORDER_COUNTERS[session_id]
    _SEGMENT_ORDER_COUNTERS[session_id] += 1
    return value


def _next_named_segment_index(name: str) -> int:
    session_id = _session_key()
    key = (session_id, name)
    value = _SEGMENT_COUNTERS[key]
    _SEGMENT_COUNTERS[key] += 1
    return value


def _planner_segment_context() -> Any:
    idx = _next_named_segment_index("planning")
    return default_span_factory.segment(
        name=f"Planning turn {idx}",
        order=_next_segment_order(),
        kind="planning",
        origin="HyperAgent Planner",
        metadata={
            "segment.semantic_role": "planner_decision",
            "segment.index": idx,
            "group_chat.name": "hyperagent",
            "group_chat.manager": "AutoGen GroupChatManager",
        },
    )


def _child_segment_context(agent_name: str) -> Any:
    role_to_name = {
        "Navigator": "Navigation subtask",
        "Editor": "Editing subtask",
        "Executor": "Execution subtask",
    }

    role_to_kind = {
        "Navigator": "navigation",
        "Editor": "editing",
        "Executor": "execution",
    }

    base = role_to_name.get(agent_name, f"{agent_name} subtask")
    kind = role_to_kind.get(agent_name, "delegated_subtask")
    idx = _next_named_segment_index(kind)

    return default_span_factory.segment(
        name=f"{base} {idx}",
        order=_next_segment_order(),
        kind=kind,
        origin=f"HyperAgent {agent_name}",
        metadata={
            "segment.semantic_role": kind,
            "segment.index": idx,
            "delegated_agent": agent_name,
            "group_chat.name": "hyperagent",
            "group_chat.manager": "AutoGen GroupChatManager",
        },
    )


def _setup_segment_context() -> Any:
    return default_span_factory.segment(
        name="Setup",
        order=_next_segment_order(),
        kind="setup",
        origin="HyperAgent.__init__",
        metadata={
            "segment.semantic_role": "setup",
        },
    )


def _output_segment_context() -> Any:
    return default_span_factory.segment(
        name="Output",
        order=_next_segment_order(),
        kind="output",
        origin="HyperAgent patch extraction",
        metadata={
            "segment.semantic_role": "output_artifact",
        },
    )


@contextmanager
def _a2a_receive_context(
    *,
    source_agent_id: str,
    target_agent_id: str,
    edge_id: str,
    message_id: str,
    channel: str,
    message_body: Optional[str],
    route_via: str,
    message_kind: str,
):
    with default_span_factory.a2a_receive(
        source_agent_id=source_agent_id,
        target_agent_id=target_agent_id,
        edge_id=edge_id,
        message_id=message_id,
        channel=channel,
        message_body=message_body,
        route_via=route_via,
        message_kind=message_kind,
    ) as span:
        try:
            span.update_name(f"receive {source_agent_id}->{target_agent_id}")
        except Exception:
            pass
        yield span


def _setup_contexts() -> list[Any]:
    return [
        _setup_segment_context(),
        default_span_factory.agent_step(
            agent_id="System",
            step_index=0,
            agent_role="system",
            agent_impl="HyperAgent",
            step_kind="setup",
            metadata={
                "group_chat.name": "hyperagent",
                "setup.kind": "tool_environment",
            },
        ),
    ]


# ---------------------------------------------------------------------------
# Tool-code parsing helpers
# ---------------------------------------------------------------------------

def _extract_tool_invocations_from_code(code_text: str) -> list[dict[str, Any]]:
    invocations = []
    for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\.\s*_run\s*\(", code_text):
        variable_name = match.group(1)
        line = code_text[: match.start()].count("\n") + 1
        invocations.append(
            {
                "variable_name": variable_name,
                "tool_name": _tool_name_from_variable(variable_name),
                "line": line,
            }
        )

    seen = set()
    unique = []
    for item in invocations:
        key = (item.get("variable_name"), item.get("tool_name"), item.get("line"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def _tool_name_from_variable(variable_name: str) -> str:
    mapping = {
        "code_search": "code_search",
        "go_to_def": "go_to_definition",
        "find_all_refs": "find_all_references",
        "get_all_symbols": "get_all_symbols",
        "get_folder_structure": "get_folder_structure",
        "open_file": "open_file",
        "find_file": "find_file",
        "editor": "editor_file",
        "open_file_gen": "open_file",
    }
    return mapping.get(variable_name, variable_name)


def _execution_action_name(
    *,
    executor_kind: str,
    code_text: str,
    tool_invocations: list[dict[str, Any]],
) -> str:
    if executor_kind == "jupyter_exec":
        if _looks_like_tool_initialization(code_text):
            return "initialize_tool_environment"
        if tool_invocations:
            return "tool_dispatch:" + _short_tool_list(
                [item["tool_name"] for item in tool_invocations]
            )
        return "python_code_execution"

    if executor_kind == "docker_exec":
        return _docker_action_name(code_text)

    return "code_execution"


def _looks_like_tool_initialization(code_text: str) -> bool:
    return (
        "from hyperagent.tools.tools import *" in code_text
        or "Initialize tools for navigation" in code_text
        or "Initialize tools for editing" in code_text
    )


def _docker_action_name(code_text: str) -> str:
    lowered = code_text.lower()
    if "pytest" in lowered:
        return "run_tests:pytest"
    if "runtests.py" in lowered:
        return "run_tests:project_runner"
    if "tox " in lowered or "\ntox" in lowered:
        return "run_tests:tox"
    if "python " in lowered or "python3 " in lowered:
        return "run_python_command"
    if "pip install" in lowered:
        return "install_dependency"
    return "bash_command"


def _short_tool_list(tool_names: list[str], *, max_items: int = 3) -> str:
    unique = []
    for name in tool_names:
        if name not in unique:
            unique.append(name)
    if len(unique) <= max_items:
        return "+".join(unique)
    return "+".join(unique[:max_items]) + f"+{len(unique) - max_items}_more"


# ---------------------------------------------------------------------------
# Generic patch/context helpers
# ---------------------------------------------------------------------------

def _patch_class_method_once(
    cls: type,
    method_name: str,
    wrapper_factory: Callable[[Callable[..., Any]], Callable[..., Any]],
    *,
    patch_key: str,
    only_if_defined_on_class: bool,
) -> None:
    if patch_key in _PATCHED:
        return

    if only_if_defined_on_class and method_name not in cls.__dict__:
        return

    original = getattr(cls, method_name, None)
    if original is None:
        return

    if getattr(original, "__llmmas_otel_patched__", False):
        _PATCHED.add(patch_key)
        return

    wrapped = wrapper_factory(original)
    setattr(wrapped, "__llmmas_otel_patched__", True)
    setattr(cls, method_name, wrapped)
    _PATCHED.add(patch_key)


@contextmanager
def _enter_all(contexts: Iterable[Any]):
    stack = []
    exc_info = (None, None, None)
    try:
        for ctx in contexts:
            entered = ctx.__enter__()
            stack.append((ctx, entered))
        yield
    except BaseException as exc:
        exc_info = (type(exc), exc, exc.__traceback__)
        raise
    finally:
        while stack:
            ctx, _ = stack.pop()
            ctx.__exit__(*exc_info)


@contextmanager
def _null_cm():
    yield


# ---------------------------------------------------------------------------
# Agent/message inference helpers
# ---------------------------------------------------------------------------

def _make_session_id(hyperagent: Any, query: str) -> str:
    explicit = os.environ.get("HYPERAGENT_OTEL_SESSION_ID")
    if explicit:
        return explicit

    repo_path = getattr(hyperagent, "repo_path", None) or "repo"
    repo_name = str(repo_path).rstrip("/").split("/")[-1]
    task = _infer_task_id(hyperagent, query) or "task"
    return f"hyperagent:{repo_name}:{task}:{uuid.uuid4().hex[:8]}"


def _infer_task_id(hyperagent: Any, query: str) -> Optional[str]:
    env_task = os.environ.get("HYPERAGENT_OTEL_TASK_ID")
    if env_task:
        return env_task

    repo_path = getattr(hyperagent, "repo_path", None)
    if repo_path:
        repo_name = str(repo_path).rstrip("/").split("/")[-1]
        if repo_name:
            return repo_name

    digest = _sha256(query or "")[:12]
    return f"query-{digest}"


def _agent_name(agent: Any) -> str:
    return (
        getattr(agent, "name", None)
        or getattr(agent, "_name", None)
        or type(agent).__name__
    )


def _is_outer_manager(agent_name: str) -> bool:
    return agent_name in OUTER_MANAGER_NAMES


def _is_manager_name(agent_name: str) -> bool:
    return _is_outer_manager(agent_name) or agent_name in INNER_MANAGER_TO_PARENT


def _next_step_index(agent_name: str) -> int:
    session_id = _session_key()
    key = (session_id, agent_name)
    idx = _STEP_COUNTERS[key]
    _STEP_COUNTERS[key] += 1
    return idx


def _infer_source_agent_for_reply(
    target_agent_name: str,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> Optional[str]:
    sender = kwargs.get("sender")
    if sender is not None:
        sender_name = _agent_name(sender)
        if not _is_manager_name(sender_name):
            return sender_name

    messages = _extract_messages(args, kwargs)

    if isinstance(messages, list) and messages:
        last = messages[-1]
        if isinstance(last, Mapping):
            name = last.get("name")
            role = last.get("role")
            candidate = name or role

            if candidate and not _is_manager_name(str(candidate)):
                return str(candidate)

    if target_agent_name == "Planner":
        return _last_real_speaker_from_messages(messages) or "Admin"

    return None


def _extract_messages(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Optional[Any]:
    messages = kwargs.get("messages")
    if messages is None and args:
        if isinstance(args[0], list):
            messages = args[0]
    return messages


def _last_real_speaker_from_messages(messages: Any) -> Optional[str]:
    if not isinstance(messages, list):
        return None

    for msg in reversed(messages):
        if not isinstance(msg, Mapping):
            continue

        candidate = msg.get("name") or msg.get("role")
        if not candidate:
            continue

        candidate = str(candidate)
        if candidate in {"user, admin", "user", "admin"}:
            return "Admin"
        if candidate in {"assistant", "system"}:
            continue
        if not _is_manager_name(candidate):
            return candidate

    return None


def _infer_last_message_content(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Optional[str]:
    messages = _extract_messages(args, kwargs)

    if isinstance(messages, list) and messages:
        last = messages[-1]
        if isinstance(last, Mapping):
            content = last.get("content")
            return _safe_str(content) if content is not None else None

    return None


def _content_from_reply(reply: Any) -> Optional[str]:
    if reply is None:
        return None

    if isinstance(reply, str):
        return reply

    if isinstance(reply, Mapping):
        content = reply.get("content")
        if content is not None:
            return _safe_str(content)

    if isinstance(reply, tuple) and reply:
        for item in reversed(reply):
            content = _content_from_reply(item)
            if content:
                return content

    return _safe_str(reply)


def _infer_planner_delegate(content: str) -> Optional[str]:
    if not content:
        return None

    if "Navigator" in content or "Codebase Navigator" in content:
        return "Navigator"
    if "Editor" in content or "Codebase Editor" in content:
        return "Editor"
    if "Executor" in content or "Codebase Executor" in content:
        return "Executor"

    return None


def _infer_message_kind(content: Optional[str]) -> str:
    if not content:
        return "message"

    lowered = content.lower()
    if "final answer" in lowered or "terminate=true" in lowered:
        return "final_answer"
    if "subgoal" in lowered or "intern name" in lowered or "request" in lowered:
        return "instruction"
    if "observation" in lowered:
        return "observation"
    if "error" in lowered or "traceback" in lowered:
        return "error"
    if "_run(" in content or "```bash" in content or "```python" in content:
        return "tool_request"

    return "message"


def _infer_agent_role(agent_name: str) -> Optional[str]:
    mapping = {
        "Admin": "user_proxy",
        "Planner": "planner",
        "Navigator": "navigator",
        "Editor": "editor",
        "Executor": "executor",
        "Inner-Navigator-Assistant": "inner_assistant",
        "Navigator Interpreter": "interpreter",
        "Inner-Editor-Assistant": "inner_assistant",
        "Editor Interpreter": "interpreter",
        "Inner-Executor-Assistant": "inner_assistant",
        "Executor Interpreter": "interpreter",
    }
    return mapping.get(agent_name)


def _make_message_id(source: Optional[str], target: Optional[str], body: Optional[str]) -> str:
    base = f"{source or 'unknown'}->{target or 'unknown'}:{body or ''}"
    return f"msg-{_sha256(base)[:16]}-{uuid.uuid4().hex[:6]}"


# ---------------------------------------------------------------------------
# Executor / tool helpers
# ---------------------------------------------------------------------------

def _infer_executor_kind(executor: Any) -> str:
    cls_name = type(executor).__name__.lower()
    if "docker" in cls_name or cls_name == "dclce":
        return "docker_exec"
    if "ipython" in cls_name or "jupyter" in cls_name or cls_name == "eice":
        return "jupyter_exec"
    return "code_exec"


def _code_blocks_to_text(code_blocks: Any) -> str:
    if not code_blocks:
        return ""

    chunks = []
    for block in code_blocks:
        language = getattr(block, "language", None) or ""
        code = getattr(block, "code", None)
        if code is None:
            code = _safe_str(block)
        chunks.append(f"```{language}\n{code}\n```")

    return "\n\n".join(chunks)


def _annotate_execution_result(span: Any, result: Any) -> None:
    exit_code = getattr(result, "exit_code", None)
    output = getattr(result, "output", None)
    code_file = getattr(result, "code_file", None)

    if exit_code is not None:
        span.set_attribute(semconv.ATTR_ENV_ACTION_EXIT_CODE, int(exit_code))
        if int(exit_code) != 0:
            span.set_status(Status(StatusCode.ERROR, f"exit_code={exit_code}"))

    if output is not None:
        output_text = _safe_str(output)
        span.set_attribute(semconv.ATTR_ENV_ACTION_OUTPUT_PREVIEW, output_text[:500])
        span.set_attribute(semconv.ATTR_ENV_ACTION_OUTPUT_SHA256, _sha256(output_text))

    if code_file is not None:
        span.set_attribute("llmmas.env_action.code_file", _safe_str(code_file))


def _tool_args_to_text(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> str:
    parts = []
    if args:
        parts.append("args=" + _safe_str(args))
    if kwargs:
        parts.append("kwargs=" + _safe_str(dict(kwargs)))
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------

def _infer_llm_model(args: tuple[Any, ...], kwargs: Mapping[str, Any], client: Any) -> str:
    direct = _first_nonempty(kwargs.get("model"), kwargs.get("request_model"), kwargs.get("engine"))
    if direct:
        return _safe_str(direct)

    for key in ("config", "llm_config", "params"):
        model = _find_model_in_object(kwargs.get(key))
        if model:
            return model

    for item in args:
        model = _find_model_in_object(item)
        if model:
            return model

    for attr in (
        "model",
        "_model",
        "config",
        "_config",
        "llm_config",
        "_llm_config",
        "config_list",
        "_config_list",
        "_clients",
        "clients",
    ):
        try:
            value = getattr(client, attr, None)
        except Exception:
            value = None
        model = _find_model_in_object(value)
        if model:
            return model

    env_model = os.environ.get("HYPERAGENT_MODEL")
    if env_model:
        return env_model

    return "unknown-model"


def _infer_llm_provider(args: tuple[Any, ...], kwargs: Mapping[str, Any], client: Any) -> str:
    direct = _first_nonempty(kwargs.get("api_type"), kwargs.get("provider"))
    if direct:
        return _safe_str(direct)

    for key in ("config", "llm_config", "params"):
        provider = _find_provider_in_object(kwargs.get(key))
        if provider:
            return provider

    for item in args:
        provider = _find_provider_in_object(item)
        if provider:
            return provider

    for attr in (
        "api_type",
        "provider",
        "config",
        "_config",
        "llm_config",
        "_llm_config",
        "config_list",
        "_config_list",
        "_clients",
        "clients",
    ):
        try:
            value = getattr(client, attr, None)
        except Exception:
            value = None
        provider = _find_provider_in_object(value)
        if provider:
            return provider

    env_provider = os.environ.get("HYPERAGENT_PROVIDER")
    if env_provider:
        return env_provider

    cls = type(client).__name__.lower()
    if "azure" in cls:
        return "azure_openai"
    if "openai" in cls:
        return "openai"
    return "unknown-provider"


def _find_model_in_object(value: Any, *, _depth: int = 0) -> Optional[str]:
    if value is None or _depth > 5:
        return None
    if isinstance(value, Mapping):
        for key in ("model", "request_model", "engine", "model_name", "model_name_or_path"):
            candidate = value.get(key)
            if candidate:
                return _safe_str(candidate)
        for key, item in value.items():
            if key == "messages":
                continue
            if isinstance(item, (Mapping, list, tuple)):
                model = _find_model_in_object(item, _depth=_depth + 1)
                if model:
                    return model
    if isinstance(value, (list, tuple)):
        for item in value:
            model = _find_model_in_object(item, _depth=_depth + 1)
            if model:
                return model
    for attr in ("model", "_model"):
        try:
            candidate = getattr(value, attr, None)
        except Exception:
            candidate = None
        if candidate:
            return _safe_str(candidate)
    return None


def _find_provider_in_object(value: Any, *, _depth: int = 0) -> Optional[str]:
    if value is None or _depth > 5:
        return None
    if isinstance(value, Mapping):
        for key in ("api_type", "provider"):
            candidate = value.get(key)
            if candidate:
                return _safe_str(candidate)
        base_url = _first_nonempty(value.get("base_url"), value.get("api_base"))
        if base_url:
            base_url_s = _safe_str(base_url).lower()
            if "openrouter" in base_url_s:
                return "openrouter"
            if "openai" in base_url_s:
                return "openai"
        for key, item in value.items():
            if key == "messages":
                continue
            if isinstance(item, (Mapping, list, tuple)):
                provider = _find_provider_in_object(item, _depth=_depth + 1)
                if provider:
                    return provider
    if isinstance(value, (list, tuple)):
        for item in value:
            provider = _find_provider_in_object(item, _depth=_depth + 1)
            if provider:
                return provider
    return None


def _first_nonempty(*values: Any) -> Optional[Any]:
    for value in values:
        if value not in (None, ""):
            return value
    return None


def _infer_llm_input(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Optional[str]:
    messages = kwargs.get("messages")
    if messages is None:
        for item in args:
            if isinstance(item, Mapping) and "messages" in item:
                messages = item["messages"]
                break
            if isinstance(item, list):
                messages = item
                break
    if messages is None:
        for key in ("config", "llm_config", "params"):
            messages = _find_messages_in_object(kwargs.get(key))
            if messages is not None:
                break
    if messages is None:
        for item in args:
            messages = _find_messages_in_object(item)
            if messages is not None:
                break
    if messages is None:
        return None
    return _safe_str(messages)


def _find_messages_in_object(value: Any, *, _depth: int = 0) -> Optional[Any]:
    if value is None or _depth > 5:
        return None
    if isinstance(value, Mapping):
        if "messages" in value:
            return value["messages"]
        for item in value.values():
            if isinstance(item, (Mapping, list, tuple)):
                messages = _find_messages_in_object(item, _depth=_depth + 1)
                if messages is not None:
                    return messages
    if isinstance(value, list):
        if all(isinstance(item, Mapping) and "role" in item for item in value):
            return value
        for item in value:
            messages = _find_messages_in_object(item, _depth=_depth + 1)
            if messages is not None:
                return messages
    if isinstance(value, tuple):
        for item in value:
            messages = _find_messages_in_object(item, _depth=_depth + 1)
            if messages is not None:
                return messages
    return None


def _infer_llm_output(result: Any) -> Optional[str]:
    if result is None:
        return None

    if isinstance(result, str):
        return result

    if isinstance(result, Mapping):
        try:
            choices = result.get("choices")
            if choices:
                first = choices[0]
                if isinstance(first, Mapping):
                    message = first.get("message")
                    if isinstance(message, Mapping) and message.get("content") is not None:
                        return _safe_str(message.get("content"))
                    if first.get("text") is not None:
                        return _safe_str(first.get("text"))
        except Exception:
            pass
        return _safe_str(result)

    choices = getattr(result, "choices", None)
    if choices:
        try:
            first = choices[0]
            message = getattr(first, "message", None)
            content = getattr(message, "content", None)
            if content is not None:
                return _safe_str(content)
            text = getattr(first, "text", None)
            if text is not None:
                return _safe_str(text)
        except Exception:
            pass

    return _safe_str(result)


def _replace_llm_response_content(response: Any, new_content: Any) -> Any:
    """
    Replace the assistant message content inside a real LLM response object.

    Tries in order:
      1. Attribute-style object: response.choices[0].message.content = new_content
      2. Dict-style object: response["choices"][0]["message"]["content"] = new_content
      3. Mixed (attribute choices, dict message): response.choices[0].message["content"]

    In-place mutation is preferred so AutoGen-specific attributes (e.g.
    message_retrieval_function) are preserved on the original object.

    Returns the (possibly mutated) response. If all attempts fail, raises
    RuntimeError so the caller can record a span attribute rather than
    silently returning a broken value.
    """
    content_str = str(new_content) if not isinstance(new_content, str) else new_content

    # --- attempt 1: attr-style choices and message ---
    try:
        choices = getattr(response, "choices", None)
        if choices is not None:
            first = choices[0]
            message = getattr(first, "message", None)
            if message is not None:
                if hasattr(message, "content"):
                    message.content = content_str
                    return response
                if isinstance(message, dict):
                    message["content"] = content_str
                    return response
    except Exception:
        pass

    # --- attempt 2: dict-style response ---
    try:
        if isinstance(response, dict):
            choices = response.get("choices")
            if choices:
                first = choices[0]
                message = first.get("message") if isinstance(first, dict) else None
                if isinstance(message, dict):
                    message["content"] = content_str
                    return response
    except Exception:
        pass

    raise RuntimeError(
        "llm.malformed_response (content_only): could not locate "
        "choices[0].message.content in the LLM response object. "
        f"Response type: {type(response).__name__}"
    )


# ---------------------------------------------------------------------------
# Tiny helpers
# ---------------------------------------------------------------------------

def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _safe_str(value: Any) -> str:
    try:
        return str(value)
    except Exception:
        return repr(value)