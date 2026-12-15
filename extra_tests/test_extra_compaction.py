"""Supplementary tests for Part 2: context compaction (TODO 2.1 / 2.2).

The public suite has one compaction test: a single compaction, one tool call
per step. These add the cases around it. Several follow the OpenHands agent
SDK's condenser tests (tests/sdk/context/condenser/), cut down to what the
assignment asks for:

- no compaction below the threshold or when it is turned off
  (test_condense_returns_view_when_no_condensation_needed);
- a second compaction sees the first summary (test_get_condensation_with_previous_summary);
- the prompt after compaction is still a valid tool-call sequence
  (tests/sdk/context/view/properties/test_tool_call_matching.py);
- a failing summarisation call (test_generate_condensation_wraps_llm_errors);
  here it only has to leave the run cleaned up.

The fake model tells requests apart the way the public test does: an action
request passes ``tools``; the compaction request does not.
"""

import json
from pathlib import Path

import pytest
from openai.types.chat import ChatCompletion

from assignment.agent import CodeAgent, StepLimitError

TASK = "fix the failing test in calc.py"


def output_for(command: str) -> str:
    """A long, recognisable output so the prompt grows and leaks are easy to spot."""
    return f"<<{command}-output>> " + (f"{command} line " * 150)


class FakeEnvironment:
    cwd = "/testbed"
    system, release, version, machine = "Linux", "6.1", "#1", "x86_64"

    def __init__(self):
        self.commands = []
        self.stop_calls = 0

    def execute(self, command, **kwargs):
        self.commands.append(command)
        return {"output": output_for(command), "returncode": 0}

    def stop(self):
        self.stop_calls += 1


def call(call_id: str, command: str) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "execute", "arguments": json.dumps({"command": command})},
    }


def action(*calls: dict, content: str = "Next step.") -> dict:
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = list(calls)
    return message


def step(i: int) -> dict:
    """Step i runs command ``cmd{i}`` with call id ``call_{i}``."""
    return action(call(f"call_{i}", f"cmd{i}"))


def completion(message: dict, completion_id: str = "chatcmpl-test") -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "id": completion_id,
            "object": "chat.completion",
            "created": 0,
            "model": "test-model",
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        }
    )


class ScriptedModel:
    """Replays ``actions`` for action requests and ``summaries`` for compactions.

    A summary entry that is an Exception is raised instead.
    """

    def __init__(self, actions, summaries=None):
        self.actions = list(actions)
        self.summaries = list(summaries or [])
        self.action_requests = []
        self.compaction_requests = []
        self.order = []

    def create(self, **kwargs):
        if "tools" in kwargs:
            self.order.append("action")
            self.action_requests.append(kwargs)
            return completion(self.actions[len(self.action_requests) - 1])
        self.order.append("compaction")
        self.compaction_requests.append(kwargs)
        index = len(self.compaction_requests) - 1
        summary = (
            self.summaries[index]
            if index < len(self.summaries)
            else f"SUMMARY-{index + 1}: progress so far."
        )
        if isinstance(summary, Exception):
            raise summary
        return completion({"role": "assistant", "content": summary}, f"chatcmpl-sum-{index}")


@pytest.fixture
def make_agent(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:0/v1")

    def _make(actions, summaries=None, threshold=1, keep_recent=1):
        agent = CodeAgent(
            TASK,
            FakeEnvironment(),
            model="test-model",
            logs_save_path=str(tmp_path / "logs.json"),
            compact_threshold_tokens=threshold,
            compaction_keep_recent_steps=keep_recent,
        )
        agent.step_limit = len(actions)
        model = ScriptedModel(actions, summaries)
        agent.client.chat.completions.create = model.create
        return agent, model

    return _make


def text_of(messages) -> str:
    return json.dumps(messages, ensure_ascii=False)


def assert_valid_tool_sequence(messages):
    """Every tool result answers a call right before it, and every call is answered.

    The Chat Completions API rejects a prompt that breaks either rule, so a
    compaction that cuts a step in half makes the next request fail.
    """
    pending: list[str] = []
    for index, message in enumerate(messages):
        role = message.get("role")
        assert role in {"system", "user", "assistant", "tool"}, f"bad role at {index}"
        if role == "tool":
            assert message.get("tool_call_id") in pending, (
                f"tool message at {index} answers no open call: {message.get('tool_call_id')}"
            )
            pending.remove(message["tool_call_id"])
            continue
        assert not pending, f"calls {pending} have no result before message {index}"
        if role == "assistant":
            pending = [c["id"] for c in message.get("tool_calls") or []]
    assert not pending, f"calls {pending} have no result at the end of the prompt"


def run_to_limit(agent):
    with pytest.raises(StepLimitError):
        agent.run()


# --------------------------------------------------------------------------
# When compaction happens (TODO 2.2)
# --------------------------------------------------------------------------


def test_compaction_off_never_calls_the_summariser(make_agent):
    agent, model = make_agent([step(i) for i in range(5)], threshold=None)

    run_to_limit(agent)

    assert model.compaction_requests == []
    assert agent.compaction_events == []
    assert len(model.action_requests) == 5


def test_below_threshold_never_compacts(make_agent):
    agent, model = make_agent([step(i) for i in range(4)], threshold=10_000_000)

    run_to_limit(agent)

    assert model.compaction_requests == []


def test_compaction_happens_before_the_action_request(make_agent):
    """Compaction must run before asking for the next action, not after it."""
    agent, model = make_agent([step(i) for i in range(3)])

    run_to_limit(agent)

    assert model.order == ["action", "action", "compaction", "action"]


def test_compaction_requests_do_not_count_as_steps_or_api_prompts(make_agent):
    """api_prompts / api_responses are evaluation bookkeeping for action requests only."""
    agent, model = make_agent([step(i) for i in range(4)])

    run_to_limit(agent)

    assert len(model.compaction_requests) >= 1
    assert agent.steps_taken == 4
    assert len(agent.api_prompts) == len(model.action_requests) == 4
    assert len(agent.api_responses) == 4
    for logged, request in zip(agent.api_prompts, model.action_requests):
        assert logged == request["messages"]


# --------------------------------------------------------------------------
# What the compaction request contains (TODO 2.1)
# --------------------------------------------------------------------------


def test_compaction_request_asks_for_the_required_working_memory(make_agent):
    """The summariser is told what to keep. Matched loosely, by keyword."""
    agent, model = make_agent([step(i) for i in range(3)])

    run_to_limit(agent)

    instructions = text_of(model.compaction_requests[0]["messages"]).lower()
    for keyword in ["objective", "constraint", "file", "command", "fail", "test", "next"]:
        assert keyword in instructions, f"compaction prompt never mentions {keyword!r}"


def test_everything_dropped_from_the_prompt_was_sent_to_the_summariser(make_agent):
    """A message may leave the prompt only by going through the summary.

    Run with a text-only final step so the retained tail is a single message;
    an off-by-one in slicing the old prefix then loses the step before it.
    """
    actions = [step(0), step(1), action(content="THINKING-ABOUT-cmd1"), step(3)]
    agent, model = make_agent(actions)

    run_to_limit(agent)

    assert len(model.compaction_requests) >= 2
    compaction_positions = [i for i, kind in enumerate(model.order) if kind == "compaction"]
    for k, position in enumerate(compaction_positions):
        before = agent.compaction_events[k]["active_prompt_before"]
        # Actions before this compaction == index of the action request right after it.
        next_action = model.order[:position].count("action")
        after = model.action_requests[next_action]["messages"]
        source = text_of(model.compaction_requests[k]["messages"])
        for marker in ["<<cmd0-output>>", "<<cmd1-output>>", "THINKING-ABOUT-cmd1"]:
            if marker in text_of(before) and marker not in text_of(after):
                assert marker in source, (
                    f"compaction {k + 1}: {marker} left the prompt without being summarised"
                )


def test_second_compaction_sees_the_first_summary(make_agent):
    """Repeated compaction must fold the old summary in, not forget it."""
    agent, model = make_agent(
        [step(i) for i in range(5)],
        summaries=["FIRST-SUMMARY-MARKER", "SECOND-SUMMARY-MARKER", "THIRD"],
    )

    run_to_limit(agent)

    assert len(model.compaction_requests) >= 2
    assert "FIRST-SUMMARY-MARKER" in text_of(model.compaction_requests[1]["messages"])


# --------------------------------------------------------------------------
# What the next action prompt looks like after compaction (TODO 2.1)
# --------------------------------------------------------------------------


def test_system_and_task_messages_stay_verbatim_and_first(make_agent):
    agent, model = make_agent([step(i) for i in range(4)])
    original = agent.build_prompt()[:2]

    run_to_limit(agent)

    for request in model.action_requests:
        assert request["messages"][:2] == original


def test_summary_text_reaches_the_next_action_prompt(make_agent):
    agent, model = make_agent([step(i) for i in range(3)], summaries=["SUMMARY-MARKER-XYZ"])

    run_to_limit(agent)

    assert "SUMMARY-MARKER-XYZ" in text_of(model.action_requests[2]["messages"])
    assert "<<cmd0-output>>" not in text_of(model.action_requests[2]["messages"])


def test_latest_parallel_step_keeps_all_its_tool_results(make_agent):
    """'The latest complete assistant action with ALL linked tool observations.'"""
    parallel = action(call("call_p1", "cmdA"), call("call_p2", "cmdB"), call("call_p3", "cmdC"))
    agent, model = make_agent([step(0), parallel, step(2)])

    run_to_limit(agent)

    prompt = model.action_requests[2]["messages"]
    text = text_of(prompt)
    for marker in ["call_p1", "call_p2", "call_p3", "<<cmdA-output>>", "<<cmdB-output>>", "<<cmdC-output>>"]:
        assert marker in text, f"{marker} was dropped from the retained step"
    assert "<<cmd0-output>>" not in text
    assert_valid_tool_sequence(prompt)


def test_latest_text_only_step_is_kept(make_agent):
    actions = [step(0), step(1), action(content="PLAN-MARKER: edit calc.py next"), step(3)]
    agent, model = make_agent(actions)

    run_to_limit(agent)

    assert "PLAN-MARKER" in text_of(model.action_requests[3]["messages"])
    assert_valid_tool_sequence(model.action_requests[3]["messages"])


def test_every_action_prompt_is_a_valid_tool_sequence(make_agent):
    """Mixed single, parallel and text-only steps over several compactions."""
    actions = [
        step(0),
        action(call("call_1a", "cmd1a"), call("call_1b", "cmd1b")),
        action(content="thinking"),
        step(3),
        action(call("call_4a", "cmd4a"), call("call_4b", "cmd4b")),
        step(5),
        action(content="more thinking"),
        step(7),
    ]
    agent, model = make_agent(actions)

    run_to_limit(agent)

    assert len(model.compaction_requests) >= 2
    for request in model.action_requests:
        assert_valid_tool_sequence(request["messages"])


def test_prompt_stays_bounded_over_a_long_run(make_agent):
    """With compaction every step, the prompt must not keep growing."""
    agent, model = make_agent([step(i) for i in range(12)])

    run_to_limit(agent)

    sizes = [len(text_of(r["messages"])) for r in model.action_requests]
    assert max(sizes[3:]) < 2 * sizes[2], f"prompt keeps growing: {sizes}"
    for event in agent.compaction_events:
        assert event["estimated_tokens_after"] < event["estimated_tokens_before"]


# Stricter than the written TODO, which says "at least the latest" step.
# compaction_keep_recent_steps is a constructor argument that
# maybe_compact_context already reads, so this checks that compact_context
# honours it too. Delete this test if you decide always keeping one is enough.
def test_keep_recent_steps_two_keeps_two_complete_steps(make_agent):
    agent, model = make_agent([step(i) for i in range(4)], keep_recent=2)

    run_to_limit(agent)

    assert model.compaction_requests, "expected a compaction"
    first_after = model.order.index("compaction")
    next_action = model.order[: first_after + 1].count("action")
    text = text_of(model.action_requests[next_action]["messages"])
    newest = next_action - 1
    for i in [newest - 1, newest]:
        assert f"<<cmd{i}-output>>" in text, f"step {i} should have been kept"
    assert "<<cmd0-output>>" not in text
    assert_valid_tool_sequence(model.action_requests[next_action]["messages"])


# --------------------------------------------------------------------------
# Bookkeeping and failure
# --------------------------------------------------------------------------


def test_compaction_response_is_returned_unchanged(make_agent):
    agent, model = make_agent([step(i) for i in range(3)], summaries=["UNCHANGED-SUMMARY"])

    run_to_limit(agent)

    event = agent.compaction_events[0]
    response = event["compaction_response"]
    assert response["id"] == "chatcmpl-sum-0"
    assert response["choices"][0]["message"]["content"] == "UNCHANGED-SUMMARY"
    assert event["compaction_prompt"] == model.compaction_requests[0]["messages"]


def test_compaction_failure_still_saves_log_and_stops_environment(make_agent, tmp_path):
    agent, model = make_agent(
        [step(i) for i in range(4)], summaries=[RuntimeError("summariser down")]
    )

    with pytest.raises(RuntimeError, match="summariser down"):
        agent.run()

    assert agent.env.stop_calls == 1
    log = json.loads(Path(tmp_path / "logs.json").read_text())
    assert len(log["prompts"]) == 2
    assert log["compactions"] == []
