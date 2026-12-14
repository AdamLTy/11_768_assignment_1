"""Supplementary tests: tool-call errors, parallel calls, and cleanup on failure.

Covers TODO 1.2 / 1.3 beyond the public suite. Some cases follow the OpenHands
agent SDK, whose tests check that every tool call in a response gets exactly
one linked result (tests/integration/tests/a07_parallel_missing_result.py) and
that a failing tool leaves the conversation able to continue
(tests/sdk/agent/test_tool_execution_error_handling.py).

Why the "one observation per call" rule matters: the Chat Completions API
rejects the next request if an assistant message has a ``tool_calls`` entry
with no ``role: tool`` message carrying the same ``tool_call_id``.
"""

import json
from pathlib import Path

import pytest
from openai.types.chat import ChatCompletion

from assignment.agent import CodeAgent, StepLimitError


class FakeEnvironment:
    cwd = "/testbed"
    system, release, version, machine = "Linux", "6.1", "#1", "x86_64"

    def __init__(self, fail_on: str | None = None):
        self.commands = []
        self.stop_calls = 0
        self.fail_on = fail_on

    def execute(self, command, **kwargs):
        self.commands.append(command)
        if command == self.fail_on:
            raise ConnectionError("sandbox connection lost")
        return {"output": f"ran {command}", "returncode": 0}

    def stop(self):
        self.stop_calls += 1


def call(call_id: str, name: str, arguments) -> dict:
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments)
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def assistant(*calls: dict, content: str = "Working.") -> dict:
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = list(calls)
    return message


def completion(message: dict) -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "test-model",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": message}],
        }
    )


@pytest.fixture
def make_agent(monkeypatch, tmp_path):
    """A CodeAgent whose model replays ``responses``; an Exception entry is raised."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:0/v1")

    def _make(responses, env=None, auto_stop_environment=True):
        agent = CodeAgent(
            "task",
            env or FakeEnvironment(),
            model="test-model",
            logs_save_path=str(tmp_path / "logs.json"),
            auto_stop_environment=auto_stop_environment,
        )
        agent.step_limit = len(responses)
        requests = []

        def create(**kwargs):
            requests.append(kwargs)
            response = responses[len(requests) - 1]
            if isinstance(response, Exception):
                raise response
            return completion(response)

        agent.client.chat.completions.create = create
        return agent, requests

    return _make


def assert_linked(calls: list[dict], observations: list[dict]) -> None:
    """Exactly one tool message per call, in the same order, with matching ids."""
    assert [o.get("role") for o in observations] == ["tool"] * len(calls)
    assert [o.get("tool_call_id") for o in observations] == [c["id"] for c in calls]
    for observation in observations:
        assert isinstance(observation.get("content"), str)


# --------------------------------------------------------------------------
# Parallel tool calls in one response
# --------------------------------------------------------------------------


def test_parallel_execute_calls_all_run_in_order(make_agent):
    agent, _ = make_agent([])
    calls = [
        call("call_a", "execute", {"command": "ls"}),
        call("call_b", "execute", {"command": "pwd"}),
        call("call_c", "execute", {"command": "whoami"}),
    ]

    observations = agent.execute_tool_calls(calls)

    assert agent.env.commands == ["ls", "pwd", "whoami"]
    assert_linked(calls, observations)
    assert "ran pwd" in observations[1]["content"]


def test_mixed_good_and_bad_parallel_calls_each_get_one_result(make_agent):
    """A bad call in the middle must not drop or reorder its neighbours' results."""
    agent, _ = make_agent([])
    calls = [
        call("call_ok_1", "execute", {"command": "ls"}),
        call("call_unknown", "not_a_tool", {"command": "rm -rf /"}),
        call("call_bad_json", "execute", "{not json"),
        call("call_ok_2", "execute", {"command": "pwd"}),
    ]

    observations = agent.execute_tool_calls(calls)

    assert agent.env.commands == ["ls", "pwd"]
    assert_linked(calls, observations)


# --------------------------------------------------------------------------
# Malformed calls: each must become a linked, recoverable observation
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("execute", "{not json"),
        ("execute", ""),
        ("execute", "[]"),
        ("execute", '"ls -la"'),
        ("execute", "{}"),
        ("send_message", json.dumps({})),
        ("not_a_tool", json.dumps({"command": "ls"})),
    ],
    ids=[
        "malformed_json",
        "empty_arguments",
        "arguments_are_a_list",
        "arguments_are_a_string",
        "missing_required_command",
        "send_message_missing_summary",
        "unknown_tool",
    ],
)
def test_bad_call_becomes_linked_observation(make_agent, name, arguments):
    agent, _ = make_agent([])
    calls = [call("call_bad", name, arguments)]

    observations = agent.execute_tool_calls(calls)

    assert agent.env.commands == [], "a bad call must not run anything"
    assert_linked(calls, observations)
    assert observations[0]["content"].strip(), "tell the model what went wrong"


def test_bad_call_is_reported_back_to_the_model_on_the_next_step(make_agent):
    """Recovery means the model sees the error and gets another turn."""
    agent, requests = make_agent(
        [
            assistant(call("call_bad", "execute", "{not json")),
            assistant(call("call_good", "execute", {"command": "ls"})),
        ]
    )

    with pytest.raises(StepLimitError):
        agent.run()

    second_prompt = requests[1]["messages"]
    replies = [m for m in second_prompt if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in replies] == ["call_bad"]
    assert agent.env.commands == ["ls"]


def test_response_without_tool_calls_does_not_crash_the_loop(make_agent):
    """Plain text (no tool call, not the completion phrase) is kept; the loop goes on."""
    agent, requests = make_agent(
        [
            assistant(content="Let me think about this first."),
            assistant(call("call_1", "execute", {"command": "ls"})),
        ]
    )

    with pytest.raises(StepLimitError):
        agent.run()

    assert len(requests) == 2
    assert "Let me think about this first." in json.dumps(requests[1]["messages"])


# --------------------------------------------------------------------------
# Transport errors from the environment
#
# Stricter than the written TODO, which only names malformed JSON and unknown
# tools. OpenHands treats a tool that raises as a recoverable error event.
# If you decide a lost sandbox should end the run instead, delete this test;
# the cleanup tests below still apply either way.
# --------------------------------------------------------------------------


def test_environment_error_becomes_observation(make_agent):
    env = FakeEnvironment(fail_on="pwd")
    agent, _ = make_agent([], env=env)
    calls = [
        call("call_a", "execute", {"command": "pwd"}),
        call("call_b", "execute", {"command": "ls"}),
    ]

    observations = agent.execute_tool_calls(calls)

    assert_linked(calls, observations)
    assert "ran ls" in observations[1]["content"]


# --------------------------------------------------------------------------
# Cleanup on failure: run() must always save the trajectory and stop the env
# --------------------------------------------------------------------------


def test_model_failure_still_saves_log_and_stops_environment(make_agent, tmp_path):
    agent, _ = make_agent(
        [
            assistant(call("call_1", "execute", {"command": "ls"})),
            RuntimeError("model API is down"),
        ]
    )

    with pytest.raises(RuntimeError, match="model API is down"):
        agent.run()

    assert agent.env.stop_calls == 1
    log = json.loads(Path(tmp_path / "logs.json").read_text())
    assert len(log["prompts"]) == 2, "both attempted requests are logged"
    assert len(log["responses"]) == 1, "only the successful one has a response"


def test_tool_failure_inside_run_still_stops_environment(make_agent, tmp_path):
    """Even if a tool error escapes execute_tool_calls, cleanup must happen."""
    env = FakeEnvironment(fail_on="boom")
    agent, _ = make_agent(
        [
            assistant(call("call_1", "execute", {"command": "boom"})),
            assistant(call("call_2", "execute", {"command": "ls"})),
        ],
        env=env,
    )

    with pytest.raises((StepLimitError, ConnectionError)):
        agent.run()

    assert env.stop_calls == 1
    assert Path(tmp_path / "logs.json").exists()


def test_step_limit_still_stops_environment(make_agent, tmp_path):
    agent, _ = make_agent([assistant(call("call_1", "execute", {"command": "ls"}))])

    with pytest.raises(StepLimitError):
        agent.run()

    assert agent.env.stop_calls == 1
    assert Path(tmp_path / "logs.json").exists()


def test_auto_stop_disabled_leaves_environment_running(make_agent):
    agent, _ = make_agent(
        [RuntimeError("model API is down")], auto_stop_environment=False
    )

    with pytest.raises(RuntimeError):
        agent.run()

    assert agent.env.stop_calls == 0
