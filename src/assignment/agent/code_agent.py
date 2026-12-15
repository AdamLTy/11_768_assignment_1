"""The Part 1 coding agent: fix a software issue and submit a git patch."""

from __future__ import annotations

import json
from typing import Any

from assignment.agent.base import (
    DEFAULT_COMPACTION_KEEP_RECENT_STEPS,
    DEFAULT_COMPACTION_MAX_TOKENS,
    Agent,
)
from assignment.agent.tools import EXECUTE_TOOL, SEND_MESSAGE_TOOL
from assignment.env import Environment

class CodeAgent(Agent):
    """An agent that fixes a software issue and submits a git patch."""

    def __init__(
        self,
        task: str,
        environment: Environment,
        model: str | None = None,
        logs_save_path: str | None = None,
        step_limit: int = 100,
        skills_path: str | None = None,
        auto_stop_environment: bool = True,
        compact_threshold_tokens: int | None = None,
        compaction_keep_recent_steps: int = DEFAULT_COMPACTION_KEEP_RECENT_STEPS,
        compaction_max_tokens: int = DEFAULT_COMPACTION_MAX_TOKENS,
    ):
        super().__init__(
            environment=environment,
            model=model,
            logs_save_path=logs_save_path,
            step_limit=step_limit,
            skills_path=skills_path,
            auto_stop_environment=auto_stop_environment,
            compact_threshold_tokens=compact_threshold_tokens,
            compaction_keep_recent_steps=compaction_keep_recent_steps,
            compaction_max_tokens=compaction_max_tokens,
        )
        self.task = task
        self.submitted_patch = ""

        # TODO(Part 1.3): Make the `execute` and `send_message` tools available
        # to the agent.
        self.tools.append(EXECUTE_TOOL)
        self.tools.append(SEND_MESSAGE_TOOL)

        # TODO(1.1.b): Construct the system prompt and task_prompt. These
        # should be usable by the `Agent.build_prompt` method.
        self.system_prompt = """
        You are an assistant for a software development team. You are given a task to fix a software issue and submit a git patch.
        The system information is as follows:
        <system_information>
        {
        "machine": {self.environment.machine},
        "release": {self.environment.release},
        "system": {self.environment.system},
        "version": {self.environment.version}
        }
        </system_information>
        If you finish the task, you should response with only one message: "User task completed".
        """

        self.task_prompt = f"""
        Your current task from the user is: {self.task}
        """

        # TODO(1.4): If any skills are available to the agent, make their
        # descriptions/metadata available to the agent in the prompt.
        if self.skills:
            self.system_prompt += "\n\nAvailable skills:\n"
            for metadata_and_content in self.skills.values():
                self.system_prompt += f"{metadata_and_content['metadata']}\n\n"

    def execute_tool_calls(
        self, tool_calls: list[dict[str, Any]]
    ) -> list[dict[str, str]]:
        """Execute ``execute`` and ``send_message`` calls in the code sandbox."""

        # TODO(Part 1.3): Parse each call, execute recognized tools, and return
        # one message per call (there may be multiple tool calls in one agent
        # response!). Malformed JSON and unknown tools must become recoverable
        # observations relayed to the agent instead of exceptions.
        observations = []
        for tool_call in tool_calls:
            name = tool_call["function"]["name"]
            try:
                arguments = json.loads(tool_call["function"]["arguments"])
                if name == "execute":
                    observations.append({"role": "tool", "tool_call_id": tool_call["id"], "content": json.dumps(self.env.execute(**arguments))})
                elif name == "send_message":
                    observations.append({"role": "tool", "tool_call_id": tool_call["id"], "content": arguments["summary"]})
                elif name == "invoke_skill":
                    observations.append({"role": "tool", "tool_call_id": tool_call["id"], "content": self.skills[arguments["name"]]["content"]})
                else:
                    observations.append({"role": "tool", "tool_call_id": tool_call["id"], "content": f"Unknown tool: {name}"})
            except Exception as e:
                observations.append({"role": "tool", "tool_call_id": tool_call["id"], "content": str(e)})
        return observations
