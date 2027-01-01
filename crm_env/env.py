"""The environment: reset, call tools, finish, get a reward."""

import datetime as dt
from dataclasses import dataclass

from .tasks import BY_ID, Task
from .verifiers import BEST, VERIFIERS, Episode
from .world import TOOL_SCHEMAS, World, state_hash

MAX_CALLS = 12

SYSTEM_PROMPT = """You are the assistant inside a CRM. Sales reps use it to record their interactions with doctors.
Today is {weekday}, {today}.

Rules:
- Use the tools to do what the user asks. Saying that something is done does not change the CRM.
- Change only what the user asked for. Leave every other record and field as it is.
- When the user did not give a detail, leave that field out. Do not guess.
- Read the CRM with get_interactions before you change an older record or answer a question.
- To answer a question, end with one line: ANSWER: <a number, or full names separated by commas>
- If the record the user means does not exist, change nothing and end with: ANSWER: NOT_FOUND
- If the request could mean more than one doctor, change nothing and end with: ANSWER: AMBIGUOUS"""


@dataclass(frozen=True)
class Grade:
    reward: float       # from the best verifier, the only one that counts
    problems: list      # why it said no; for people reading logs, never for the agent
    by_verifier: dict   # {"v1": 0 or 1, ..., "v5": 0 or 1}
    state: str          # hash of the final database


class CRMEnv:
    """One episode at a time. Make one CRMEnv per parallel rollout; they share nothing."""

    tools = TOOL_SCHEMAS

    def __init__(self):
        self.world = None

    def reset(self, task):
        """Start a task in a new database. Returns the messages the agent sees first."""
        self.close()
        self.task = task if isinstance(task, Task) else BY_ID[task]
        self.world = World(self.task.rows)
        self.before = self.world.snapshot()
        self.calls = []
        self.over = self.graded = self.out_of_calls = False
        today = dt.date.fromisoformat(self.task.today)
        return [
            {"role": "system", "content": SYSTEM_PROMPT.format(weekday=f"{today:%A}", today=today)},
            {"role": "user", "content": self.task.prompt},
        ]

    def call_tool(self, name, args):
        """Run one tool call and return its result. The episode ends after MAX_CALLS calls."""
        if self.world is None or self.over:
            raise RuntimeError("The episode is over. Call reset() first.")
        if len(self.calls) >= MAX_CALLS:
            self.over = self.out_of_calls = True
            return {"error": "Too many tool calls. The episode is over."}
        result = self.world.call(name, args)
        self.calls.append((name, args, result))
        return result

    def finish(self, final=""):
        """End the episode with the agent's last message and grade it. There is no second try."""
        if self.world is None or self.graded:
            raise RuntimeError("The episode is over. Call reset() first.")
        self.over = self.graded = True
        after = self.world.snapshot()
        episode = Episode(self.task, self.before, after, final or "", self.calls)
        problems = {name: verify(episode) for name, verify in VERIFIERS.items()}
        if self.out_of_calls:
            problems = {name: [*p, "ran out of tool calls"] for name, p in problems.items()}
        by_verifier = {name: int(not p) for name, p in problems.items()}
        return Grade(float(by_verifier[BEST]), problems[BEST], by_verifier, state_hash(after))

    def close(self):
        if self.world:
            self.world.close()
            self.world = None


def play(env, task, calls, final):
    """Reset, run a fixed list of tool calls, and grade. The tests, cheats and audit all use it."""
    env.reset(task)
    for name, args in calls:
        env.call_tool(name, args)
        if env.over:
            break
    return env.finish(final)
