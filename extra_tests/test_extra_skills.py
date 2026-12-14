"""Supplementary tests: discovering, validating and invoking skills (TODO 1.4).

The public suite only checks that the catalog names a skill without its body.
These add the cases the private suite is said to cover: duplicate and
malformed skills. Some cases were suggested by the skill-loading tests of the
OpenHands agent SDK (tests/sdk/skills/), cut down to what TODO 1.4 asks for.

Every malformed case must fail with a clear ``ValueError`` while the agent is
built, never with a stray ``AttributeError``/``TypeError`` and never by
loading the bad skill silently.
"""

import json
from pathlib import Path
import textwrap

import pytest

from assignment.agent import CodeAgent


class FakeEnvironment:
    cwd = "/testbed"
    system, release, version, machine = "Linux", "6.1", "#1", "x86_64"

    def __init__(self):
        self.commands = []

    def execute(self, command, **kwargs):
        self.commands.append(command)
        return {"output": "", "returncode": 0}


GOOD_BODY = "Write patch.txt, then call send_message with its contents.\n"


def write_skill(root: Path, directory: str, text: str) -> Path:
    folder = root / directory
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "SKILL.md"
    path.write_text(textwrap.dedent(text).lstrip("\n"))
    return path


def good_skill(name: str, description: str = "Use it when done.") -> str:
    return f"---\nname: {name}\ndescription: {description}\n---\n\n{GOOD_BODY}"


@pytest.fixture
def build(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:0/v1")

    def _build(skills_path):
        return CodeAgent(
            "task",
            FakeEnvironment(),
            model="test-model",
            logs_save_path=str(tmp_path / "logs.json"),
            skills_path=str(skills_path),
        )

    return _build


@pytest.fixture
def skills_dir(tmp_path):
    root = tmp_path / "skills"
    root.mkdir()
    return root


# --------------------------------------------------------------------------
# Valid skills
# --------------------------------------------------------------------------


def test_valid_skills_are_keyed_by_frontmatter_name(build, skills_dir):
    """Two well-formed skills load, keyed by the ``name`` in their frontmatter."""
    write_skill(skills_dir, "alpha", good_skill("alpha"))
    write_skill(skills_dir, "beta", good_skill("beta", "Another skill."))

    agent = build(skills_dir)

    assert set(agent.skills) == {"alpha", "beta"}
    for name, skill in agent.skills.items():
        assert name in skill["metadata"]
        assert GOOD_BODY.strip() not in skill["metadata"], (
            "metadata goes in the catalog and must not carry the skill body"
        )
        assert GOOD_BODY.strip() in skill["content"], (
            "content is what invoke_skill returns and must hold the whole file"
        )


def test_empty_skills_directory_registers_no_skill_tool(build, skills_dir):
    """With no skills there is nothing to invoke, so the tool is not offered."""
    agent = build(skills_dir)

    assert agent.skills == {}
    names = [tool["function"]["name"] for tool in agent.tools]
    assert "invoke_skill" not in names


def test_skills_path_that_is_missing_is_rejected(build, tmp_path):
    with pytest.raises(ValueError):
        build(tmp_path / "does-not-exist")


def test_skills_path_that_is_a_file_is_rejected(build, tmp_path):
    a_file = tmp_path / "not-a-dir"
    a_file.write_text("hello")
    with pytest.raises(ValueError):
        build(a_file)


# --------------------------------------------------------------------------
# Duplicate skills
# --------------------------------------------------------------------------


def test_duplicate_names_in_different_directories_are_rejected(build, skills_dir):
    """Two folders whose frontmatter claims the same name is ambiguous.

    ``invoke_skill(name=...)`` could not tell them apart, so loading must fail
    rather than let the second silently overwrite the first.
    """
    write_skill(skills_dir, "first", good_skill("same-name"))
    write_skill(skills_dir, "second", good_skill("same-name", "Different text."))

    with pytest.raises(ValueError, match="same-name"):
        build(skills_dir)


# --------------------------------------------------------------------------
# Malformed skills
# --------------------------------------------------------------------------

MALFORMED = {
    "no_frontmatter_at_all": """
        # A skill with no header
        Just instructions.
        """,
    "frontmatter_not_at_head_of_file": """
        # Select move
        Look at the board first.
        ---
        name: select-move
        description: pick a move
        ---
        """,
    "frontmatter_never_closed": """
        ---
        name: unclosed
        description: the closing marker is missing
        """,
    "empty_frontmatter": """
        ---
        ---
        body
        """,
    "invalid_yaml": """
        ---
        name: [unbalanced
        description: broken
        ---
        body
        """,
    "frontmatter_is_a_list": """
        ---
        - name
        - description
        ---
        body
        """,
    "frontmatter_is_a_plain_string": """
        ---
        just some words
        ---
        body
        """,
    "missing_name": """
        ---
        description: no name here
        ---
        body
        """,
    "missing_description": """
        ---
        name: no-description
        ---
        body
        """,
    "null_name": """
        ---
        name:
        description: the name key is present but empty
        ---
        body
        """,
}


@pytest.mark.parametrize("case", sorted(MALFORMED))
def test_malformed_skill_is_rejected_with_value_error(build, skills_dir, case):
    write_skill(skills_dir, "bad", MALFORMED[case])

    with pytest.raises(ValueError):
        build(skills_dir)


def test_one_malformed_skill_rejects_the_whole_catalog(build, skills_dir):
    """A good skill next to a bad one still fails: the error must not be skipped."""
    write_skill(skills_dir, "good", good_skill("good"))
    write_skill(skills_dir, "bad", MALFORMED["missing_name"])

    with pytest.raises(ValueError):
        build(skills_dir)


# --------------------------------------------------------------------------
# Invoking skills through the tool call
# --------------------------------------------------------------------------


def invoke_call(arguments: str, call_id: str = "call_skill") -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "invoke_skill", "arguments": arguments},
    }


def test_invoke_skill_returns_full_content(build, skills_dir):
    write_skill(skills_dir, "alpha", good_skill("alpha"))
    agent = build(skills_dir)

    [observation] = agent.execute_tool_calls([invoke_call(json.dumps({"name": "alpha"}))])

    assert observation["tool_call_id"] == "call_skill"
    assert GOOD_BODY.strip() in observation["content"]


@pytest.mark.parametrize(
    "arguments",
    [
        json.dumps({"name": "no-such-skill"}),
        json.dumps({}),
        json.dumps({"name": 42}),
        "{not json",
    ],
    ids=["unknown_name", "missing_name", "non_string_name", "malformed_json"],
)
def test_bad_invoke_skill_call_is_recoverable(build, skills_dir, arguments):
    """A bad invoke_skill call becomes an observation, not a KeyError/TypeError.

    The model asked for something, so it must get a tool message back for that
    call id telling it what went wrong, and the run carries on.
    """
    write_skill(skills_dir, "alpha", good_skill("alpha"))
    agent = build(skills_dir)

    observations = agent.execute_tool_calls([invoke_call(arguments)])

    assert len(observations) == 1
    assert observations[0]["role"] == "tool"
    assert observations[0]["tool_call_id"] == "call_skill"
    assert GOOD_BODY.strip() not in observations[0]["content"]
