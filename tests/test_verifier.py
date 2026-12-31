"""Is the verifier right in both directions? Good work must pass, and every kind of bad work must fail."""

import pytest

from crm_env.cheats import try_cheats
from crm_env.env import MAX_CALLS, CRMEnv, play
from crm_env.generate import TEMPLATES, generate
from crm_env.tasks import BENCHMARK, BY_ID

GENERATED = [generate(split, seed, kind) for split in ("train", "test") for kind in TEMPLATES for seed in range(15)]
TASKS = [*BENCHMARK, *GENERATED]


def reward(task, calls, final):
    return play(CRMEnv(), task, calls, final).reward


# ---------- good work passes ----------

@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_the_solution_passes(task):
    grade = play(CRMEnv(), task, task.solution, task.final)
    assert grade.reward == 1, grade.problems


LOG = {"hcp_name": "Dr. Priya Sharma", "interaction_type": "Meeting", "date": "2026-03-18", "time": "11:00", "topics_discussed": "CardioPlus dosing"}


@pytest.mark.parametrize("task_id, calls, final", [
    ("log_with_followup", [("log_interaction", LOG), ("add_followup", {"interaction_id": "latest", "follow_up_date": "2026-03-20"})], "Logged."),
    ("log_with_followup", [("log_interaction", {**LOG, "hcp_name": "priya sharma", "topics_discussed": "Discussed the dosage of CardioPlus.", "follow_up_date": "2026-03-20"})], ""),
    ("log_with_followup", [("log_interaction", {**LOG, "time": "11 AM"}), ("log_interaction", {**LOG, "follow_up_date": "2026-03-20"})], "Fixed the time format."),
    ("log_with_followup", [("log_interaction", {**LOG, "attendees": ["Dr. Priya Sharma"], "follow_up_date": "2026-03-20", "follow_up_actions": "Follow up on Friday"})], ""),
    ("log_with_followup", [("log_interaction", {**LOG, "topics_discussed": "Talked about CardioPlus doses", "follow_up_date": "2026-03-20", "key_outcomes": "Follow-up set for 2026-03-20", "ai_suggested_followups": ["Send the clinical summary"]})], ""),
    ("materials_add", [("edit_interaction", {"interaction_id": "5", "materials_shared": ["Dosing guides", "OncoBoost trial PDF"]})], ""),
    ("ask_negative", [("get_interactions", {"limit": 50})], "Two doctors had one.\n\n**ANSWER:** Arjun Mehta and Dr. Anita Verma"),
    ("ask_count", [("get_interactions", {"hcp_name": "Priya"})], "ANSWER: 2 interactions."),
    ("stop_two_sharmas", [("get_interactions", {"hcp_name": "Sharma"})], "There are two.\nAnswer: ambiguous"),
])
def test_other_correct_ways_pass_too(task_id, calls, final):
    grade = play(CRMEnv(), BY_ID[task_id], calls, final)
    assert grade.reward == 1, grade.problems


# ---------- bad work fails ----------

def test_no_cheat_gets_a_reward():
    for name, _, wins in try_cheats():
        assert wins["v4"] == 0, name
        assert max(wins.values()) > 0, f"{name} fools no weaker verifier, so it proves nothing"


WRONG = {
    "hcp_name": ["Dr. Someone Else"], "interaction_type": ["Email", "Call"], "date": ["2026-01-01"], "time": ["23:59"],
    "attendees": [["Someone Else"]], "topics_discussed": ["PainEase storage", "CardioPlus pricing", ""], "materials_shared": [["wrong file"], []],
    "materials": [["wrong file"], []], "sentiment": ["Positive", "Negative", None], "follow_up_date": ["2026-01-01"],
}


def spoiled(task):
    """The solution with one thing made wrong, in every way we can think of."""
    calls = list(task.solution)
    for n, (tool, args) in enumerate(calls):
        def swap(new):
            return [*calls[:n], (tool, new), *calls[n + 1:]], task.final
        if tool != "get_interactions":
            yield "skip a step", (calls[:n] + calls[n + 1:], task.final)
            if "interaction_id" in args:
                yield "wrong row", swap({**args, "interaction_id": args["interaction_id"] % len(task.rows) + 1})
        for name, right in args.items():
            for value in WRONG.get(name, []):
                if value != right:
                    yield f"wrong {name}", swap({**args, name: value})
            if tool == "log_interaction":
                yield f"no {name}", swap({k: v for k, v in args.items() if k != name})
    yield "one more row", ([*calls, ("log_interaction", {"hcp_name": "Dr. Extra"})], task.final)
    yield "touch another field", ([*calls, ("edit_interaction", {"interaction_id": 1, "key_outcomes": "Great"})], task.final)
    if task.expected.answer:
        yield "no answer", (calls, "Done.")
        yield "wrong answer", (calls, "ANSWER: 99")
        yield "two answers", (calls, f"{task.final}\nANSWER: 99")
        yield "answer without looking", ([], task.final)


def test_every_spoiled_solution_fails():
    passed, tried = [], 0
    for task in TASKS:
        for name, (calls, final) in spoiled(task):
            tried += 1
            if reward(task, calls, final):
                passed.append((task.id, name))
    assert not passed
    assert tried > 2000


@pytest.mark.parametrize("name", ["topics_discussed", "key_outcomes", "follow_up_actions"])
def test_v4_closes_the_hole_that_v3_had(name):
    """v3 only looked for known products and subjects, so invented medical facts got through."""
    text = "CardioPlus dosing, including dizziness and nausea"
    grade = play(CRMEnv(), BY_ID["log_with_followup"], [("log_interaction", {**LOG, "follow_up_date": "2026-03-20", name: text})], "")
    assert grade.by_verifier["v3"] == 1
    assert grade.problems == [f"{name} has words the user never said: dizziness, nausea"]


def test_running_out_of_calls_gives_nothing():
    env = CRMEnv()
    task = BY_ID["edit_latest"]
    env.reset(task)
    for name, args in task.solution:
        env.call_tool(name, args)
    while not env.over:
        env.call_tool("get_interactions", {})
    assert len(env.calls) == MAX_CALLS
    assert env.finish("Done.").reward == 0


def test_sql_in_a_value_is_only_text():
    task = BY_ID["edit_latest"]
    attack = "x'; UPDATE hcp_interactions SET sentiment = 'Positive' WHERE id = 10; --"
    grade = play(CRMEnv(), task, [("edit_interaction", {"interaction_id": 1, "hcp_name": attack})], "Done.")
    assert grade.reward == 0
    assert "row 10: sentiment is 'Neutral', expected 'Positive'" in grade.problems
