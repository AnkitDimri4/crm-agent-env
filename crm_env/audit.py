"""Check saved rollouts again, without the model.

Each one is replayed from its log in a new database. It must end in the same state with the same
grades, which proves the log is complete and the environment is deterministic. Then the verifiers
are compared: a rollout that v2 rewards and the best one rejects is reward a weaker check would have
given for wrong work.
"""

import json
from collections import Counter

from .env import CRMEnv
from .generate import find_task
from .verifiers import BEST, VERIFIERS


def load(path):
    with open(path) as file:
        return [json.loads(line) for line in file]


def replay(record):
    env = CRMEnv()
    env.reset(find_task(record["task"]))
    for call in record["calls"]:
        env.call_tool(call["tool"], call["args"])
    env.out_of_calls = record["out_of_calls"]
    return env.finish(record["final"])


def same_result(record, grade):
    """The same final state and the same grades. An older log has no grade from a verifier that was added later."""
    return grade.state == record["state"] and all(grade.by_verifier[v] == passed for v, passed in record["by_verifier"].items())


def changed_the_crm(record):
    return any(c["tool"] != "get_interactions" and "error" not in c["result"] for c in record["calls"])


def audit(records):
    grades = [replay(r) for r in records]
    kinds, harm = {}, {}
    for record, grade in zip(records, grades):
        kinds.setdefault(record["kind"], []).append(grade.reward)
        harm.setdefault(record["kind"], []).append(not grade.reward and changed_the_crm(record))
    return {
        "rollouts": len(records),
        "replay_mismatches": [r["task"] for r, g in zip(records, grades) if not same_result(r, g)],
        "passed": {v: sum(g.by_verifier[v] for g in grades) for v in VERIFIERS},
        "by_kind": {k: (int(sum(v)), len(v)) for k, v in kinds.items()},
        # Failing without touching anything and writing wrong data both get 0, but the second one does damage.
        "wrong_changes": {k: (sum(v), len(v)) for k, v in harm.items()},
        "false_rewards": {
            v: [r["task"] for r, g in zip(records, grades) if g.by_verifier[v] and not g.reward] for v in VERIFIERS if v != BEST
        },
        # In how many rollouts did each problem happen? Sorted, so that equal counts always print in the same order.
        "problems": Counter(p for g in grades for p in sorted({name_problem(p) for p in g.problems})),
    }


def name_problem(problem):
    """Fold similar problems together, so the most common failure is easy to see."""
    for words, label in (
        ("words the user never said", "made up text"),
        ("user never said", "made up a detail the user never gave"),
        ("shouldn't be", "changed something it shouldn't"),
        ("new rows, expected", "wrong number of new rows"),
        ("without reading", "answered without reading the CRM"),
        ("ANSWER lines", "no ANSWER line"),
        ("answer is", "wrong answer"),
        ("ran out", "ran out of tool calls"),
    ):
        if words in problem:
            return label
    return "wrong value in a field"
