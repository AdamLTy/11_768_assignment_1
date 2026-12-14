"""Supplementary tests for Part 3: parallel chess calls and transport errors.

These fail with NotImplementedError until Part 3 is written; that is expected.
Everything is offline: the chess server is an ``httpx.MockTransport`` and the
sandbox is a fake ``execute``.

Rules under test, from ASSIGNMENT.md Part 3.1 / 3.3 / 3.4:
- execute at most one move from a set of parallel calls, reject the rest
  recoverably;
- malformed JSON, unknown tools, illegal moves and network errors become
  ``<chess_error>`` observations linked by ``tool_call_id``;
- ``finished`` follows ``game_over``.
"""

import base64
import json

import httpx
import pytest

from assignment.agent import ChessAgent
from assignment.agent.chess_tools import (
    _invoke_skill,
    _play_move,
    _run_python,
    _simulate_move,
)

INITIAL_STATE = {
    "status": "White to move",
    "turn": "white",
    "in_check": False,
    "game_over": False,
    "fen": "initial-fen",
    "squares": {"e1": "K", "e2": "P", "e7": "p", "e8": "k"},
    "history": [],
    "legal_moves": ["e2e4", "d2d4"],
    "human_move": None,
    "engine_move": None,
}

AFTER_E4 = {
    **INITIAL_STATE,
    "fen": "after-e4-fen",
    "history": [{"ply": 1, "san": "e4"}, {"ply": 2, "san": "e5"}],
    "legal_moves": ["g1f3"],
    "human_move": "e2e4",
    "engine_move": "e7e5",
}

GAME_OVER = {**AFTER_E4, "fen": "mate-fen", "game_over": True, "status": "checkmate"}

SIMULATED = {**INITIAL_STATE, "fen": "simulated-fen", "turn": "black"}


class FakeChessEnvironment:
    cwd = "/testbed"
    server_url = "http://chess.test"
    system, release, version, machine = "Linux", "6.1", "#1", "x86_64"

    def __init__(self, returncode: int = 0, output: str = ""):
        self.commands = []
        self.returncode = returncode
        self.output = output or json.dumps({"stdout": "hi\n", "stderr": "", "error": None})

    def execute(self, command, **kwargs):
        self.commands.append(command)
        return {"output": self.output, "returncode": self.returncode, "stderr": "boom"}

    def stop(self):
        pass


def make_client(move_behaviour: str = "normal"):
    """A mock chess server. ``move_behaviour`` picks how /api/move responds."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        path = request.url.path
        if path in ("/api/reset", "/api/state"):
            return httpx.Response(200, json=INITIAL_STATE)
        if path == "/api/move":
            if move_behaviour == "connect_error":
                raise httpx.ConnectError("connection refused", request=request)
            if move_behaviour == "timeout":
                raise httpx.ReadTimeout("server too slow", request=request)
            if move_behaviour == "html_500":
                return httpx.Response(500, text="<html>Internal Server Error</html>")
            if move_behaviour == "game_over":
                return httpx.Response(200, json=GAME_OVER)
            body = json.loads(request.content)
            if body == {"move": "e2e4"}:
                return httpx.Response(200, json=AFTER_E4)
            return httpx.Response(400, json={"detail": "illegal move"})
        if path == "/api/simulate":
            if move_behaviour == "connect_error":
                raise httpx.ConnectError("connection refused", request=request)
            body = json.loads(request.content)
            if body.get("fen") == "bad-fen":
                return httpx.Response(400, json={"detail": "invalid FEN"})
            return httpx.Response(200, json=SIMULATED)
        return httpx.Response(404, json={"detail": "not found"})

    client = httpx.Client(base_url="http://chess.test", transport=httpx.MockTransport(handler))
    client.requests = requests
    return client


def move_requests(client) -> list[httpx.Request]:
    return [r for r in client.requests if r.url.path == "/api/move"]


@pytest.fixture
def build(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://model.test/v1")

    def _build(move_behaviour: str = "normal"):
        client = make_client(move_behaviour)
        agent = ChessAgent(
            FakeChessEnvironment(),
            model="test-model",
            http_client=client,
            auto_stop_environment=False,
        )
        return agent, client

    return _build


def call(call_id: str, name: str, arguments) -> dict:
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def assert_linked(calls, observations):
    assert [o.get("role") for o in observations] == ["tool"] * len(calls)
    assert [o.get("tool_call_id") for o in observations] == [c["id"] for c in calls]


# --------------------------------------------------------------------------
# Parallel play_move calls
# --------------------------------------------------------------------------


def test_two_parallel_moves_play_only_one(build):
    agent, client = build()
    calls = [
        call("move_1", "play_move", {"move": "e2e4"}),
        call("move_2", "play_move", {"move": "d2d4"}),
    ]

    observations = agent.execute_tool_calls(calls)

    assert len(move_requests(client)) == 1, "the board changed after the first move"
    assert_linked(calls, observations)
    assert "<chess_error>" not in observations[0]["content"]
    assert "<chess_error>" in observations[1]["content"]
    assert agent.last_state == AFTER_E4


def test_many_parallel_moves_all_get_results(build):
    agent, client = build()
    calls = [call(f"move_{i}", "play_move", {"move": "e2e4"}) for i in range(5)]

    observations = agent.execute_tool_calls(calls)

    assert len(move_requests(client)) == 1
    assert_linked(calls, observations)
    assert all("<chess_error>" in o["content"] for o in observations[1:])


def test_unknown_tool_next_to_a_move_is_rejected_but_move_still_plays(build):
    agent, client = build()
    calls = [
        call("bad_tool", "resign", {}),
        call("move_1", "play_move", {"move": "e2e4"}),
    ]

    observations = agent.execute_tool_calls(calls)

    assert_linked(calls, observations)
    assert "<chess_error>" in observations[0]["content"]
    assert len(move_requests(client)) == 1
    assert agent.last_state == AFTER_E4


# --------------------------------------------------------------------------
# Transport errors and bad server responses
# --------------------------------------------------------------------------


@pytest.mark.parametrize("behaviour", ["connect_error", "timeout", "html_500"])
def test_transport_failure_is_recoverable(build, behaviour):
    agent, _ = build(behaviour)
    calls = [call("move_1", "play_move", {"move": "e2e4"})]

    observations = agent.execute_tool_calls(calls)

    assert_linked(calls, observations)
    assert "<chess_error>" in observations[0]["content"]
    assert agent.last_state == INITIAL_STATE, "a failed move must not change the state"
    assert agent.finished is False


def test_game_over_sets_finished(build):
    agent, _ = build("game_over")

    agent.execute_tool_calls([call("move_1", "play_move", {"move": "e2e4"})])

    assert agent.finished is True
    assert agent.last_state == GAME_OVER


# --------------------------------------------------------------------------
# _play_move directly
# --------------------------------------------------------------------------


def test_play_move_returns_serialized_json():
    result = _play_move(make_client(), json.dumps({"move": "e2e4"}))
    assert json.loads(result) == AFTER_E4


@pytest.mark.parametrize(
    "arguments",
    ["{not json", "[]", '"e2e4"', "{}", json.dumps({"move": 42}), json.dumps({"move": None})],
    ids=["malformed_json", "list", "string", "missing_move", "int_move", "null_move"],
)
def test_play_move_bad_arguments_send_nothing(arguments):
    client = make_client()
    result = _play_move(client, arguments)
    assert "<chess_error>" in result
    assert move_requests(client) == []


@pytest.mark.parametrize("behaviour", ["connect_error", "timeout", "html_500"])
def test_play_move_transport_errors(behaviour):
    result = _play_move(make_client(behaviour), json.dumps({"move": "e2e4"}))
    assert "<chess_error>" in result


# --------------------------------------------------------------------------
# _simulate_move directly
# --------------------------------------------------------------------------


def test_simulate_move_returns_serialized_json():
    result = _simulate_move(make_client(), json.dumps({"fen": "some-fen", "move": "e2e4"}))
    assert json.loads(result) == SIMULATED


def test_simulate_move_without_move_is_allowed():
    client = make_client()
    result = _simulate_move(client, json.dumps({"fen": "some-fen"}))
    assert json.loads(result) == SIMULATED


@pytest.mark.parametrize(
    "arguments",
    [
        "{not json",
        "[]",
        json.dumps({}),
        json.dumps({"fen": 7}),
        json.dumps({"fen": "some-fen", "move": 7}),
        json.dumps({"fen": "bad-fen"}),
    ],
    ids=["malformed_json", "list", "missing_fen", "non_string_fen", "non_string_move", "server_rejects"],
)
def test_simulate_move_errors(arguments):
    assert "<chess_error>" in _simulate_move(make_client(), arguments)


def test_simulate_move_transport_error():
    result = _simulate_move(make_client("connect_error"), json.dumps({"fen": "some-fen"}))
    assert "<chess_error>" in result


def test_simulate_move_does_not_play_a_move():
    client = make_client()
    _simulate_move(client, json.dumps({"fen": "some-fen", "move": "e2e4"}))
    assert move_requests(client) == []


# --------------------------------------------------------------------------
# _run_python and _invoke_skill directly
# --------------------------------------------------------------------------


def test_run_python_sends_base64_code_to_the_sandbox():
    env = FakeChessEnvironment()
    code = "print('it\\'s \"quoted\" $HOME')"

    result = _run_python(env, 8000, json.dumps({"code": code}))

    assert len(env.commands) == 1
    command = env.commands[0]
    command_text = " ".join(command) if isinstance(command, list) else command
    assert base64.b64encode(code.encode()).decode() in command_text
    assert "8000" in command_text
    assert json.loads(result)["stdout"] == "hi\n"


@pytest.mark.parametrize(
    "arguments",
    ["{not json", "[]", json.dumps({}), json.dumps({"code": 5})],
    ids=["malformed_json", "list", "missing_code", "non_string_code"],
)
def test_run_python_bad_arguments_do_not_reach_the_sandbox(arguments):
    env = FakeChessEnvironment()
    assert "<chess_error>" in _run_python(env, 8000, arguments)
    assert env.commands == []


def test_run_python_sandbox_failure_is_chess_error():
    env = FakeChessEnvironment(returncode=1, output="")
    assert "<chess_error>" in _run_python(env, 8000, json.dumps({"code": "print(1)"}))


SKILLS = {"select-move": {"metadata": "name: select-move", "content": "FULL SKILL BODY"}}


def test_invoke_skill_returns_content():
    assert "FULL SKILL BODY" in _invoke_skill(SKILLS, json.dumps({"name": "select-move"}))


@pytest.mark.parametrize(
    "arguments",
    ["{not json", json.dumps({"name": "nope"}), json.dumps({"name": 3}), json.dumps({})],
    ids=["malformed_json", "unknown_name", "non_string_name", "missing_name"],
)
def test_invoke_skill_errors(arguments):
    assert "<chess_error>" in _invoke_skill(SKILLS, arguments)
