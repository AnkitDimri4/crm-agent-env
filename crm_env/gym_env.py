"""The same environment behind the standard Gymnasium API (reset and step), with text in and out.

An action is one JSON object:
    {"tool": "add_followup", "args": {"interaction_id": 5, "follow_up_date": "2026-03-23"}}
    {"final": "Done."}          ends the episode and returns the reward
"""

import json
import string

import gymnasium
from gymnasium.spaces import Text

from .env import CRMEnv
from .generate import find_task, generate
from .tasks import BENCHMARK


class CRMGymEnv(gymnasium.Env):
    metadata = {"render_modes": []}

    def __init__(self, split="benchmark"):
        """split: "benchmark" (the 27 fixed tasks), "train" or "test" (generated from the seed)."""
        self.split = split
        self.env = CRMEnv()
        self.action_space = Text(max_length=20_000, charset=string.printable)
        self.observation_space = Text(max_length=2_000_000, charset=string.printable)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "task_id" in options:
            task = find_task(options["task_id"])
        elif self.split == "benchmark":
            task = BENCHMARK[self.np_random.integers(len(BENCHMARK))]
        else:
            task = generate(self.split, int(self.np_random.integers(2**31)))
        messages = self.env.reset(task)
        return json.dumps({"messages": messages, "tools": self.env.tools}), {"task_id": task.id}

    def step(self, action):
        try:
            action = json.loads(action)
        except (ValueError, RecursionError):
            action = None
        if isinstance(action, dict) and isinstance(action.get("final"), str):
            grade = self.env.finish(action["final"])
            return "{}", grade.reward, True, False, {"grade": grade}
        if not isinstance(action, dict):
            action = {}
        result = self.env.call_tool(action.get("tool"), action.get("args", {}))
        if self.env.out_of_calls:
            return json.dumps(result), 0.0, False, True, {"grade": self.env.finish()}
        return json.dumps(result), 0.0, False, False, {}

    def close(self):
        self.env.close()
