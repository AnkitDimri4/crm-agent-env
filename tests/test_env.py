"""Is the environment clean, repeatable and closed? No leaks between episodes, or from the answer key."""

import dataclasses
import json
import os
import random
import subprocess
import sys

import pytest
from gymnasium.utils.env_checker import check_env

from crm_env.__main__ import main
from crm_env.audit import audit
from crm_env.env import CRMEnv, play
from crm_env.generate import POOLS, generate
from crm_env.gym_env import CRMGymEnv
from crm_env.rollout import rollout
from crm_env.tasks import BENCHMARK, BY_ID, ROWS
from crm_env.verifiers import BEST
from crm_env.world import FIELDS, TOOLS, World, state_hash

START = "36a322b1e452d2fb"  # the starting database, the same on every machine


def test_the_start_state_never_changes():
    assert state_hash(World(ROWS).snapshot()) == START


def test_reset_wipes_everything():
    env = CRMEnv()
    for _ in range(200):
        env.reset("edit_latest")
        assert state_hash(env.before) == START
        env.call_tool("log_interaction", {"hcp_name": "Dr. Leftover"})
        env.call_tool("edit_interaction", {"interaction_id": 1, "sentiment": "Negative"})


def test_two_environments_share_nothing():
    a, b = CRMEnv(), CRMEnv()
    a.reset("edit_latest"), b.reset("edit_latest")
    a.call_tool("log_interaction", {"hcp_name": "Dr. Only In A"})
    assert state_hash(b.world.snapshot()) == START


def test_same_results_in_a_new_process():
    """Python shuffles sets differently in each process, so this catches hidden randomness."""
    code = (
        "from crm_env.env import CRMEnv, play; from crm_env.generate import generate; from crm_env.tasks import BENCHMARK\n"
        "tasks = [*BENCHMARK, *(generate('train', s) for s in range(100))]\n"
        "print([(t.prompt, play(CRMEnv(), t, t.solution, t.final)) for t in tasks])"
    )
    outputs = {
        subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env={**os.environ, "PYTHONHASHSEED": str(seed)}).stdout
        for seed in (0, 1, 2)
    }
    assert len(outputs) == 1


def test_the_agent_never_sees_the_answer_key():
    for task in BENCHMARK:
        text, info = CRMGymEnv().reset(options={"task_id": task.id})
        messages = json.loads(text)["messages"]
        assert [m["role"] for m in messages] == ["system", "user"]
        assert messages[1]["content"] == task.prompt
        assert info == {"task_id": task.id}
        assert messages[0]["content"] == CRMEnv().reset("log_basic")[0]["content"]  # the same rules for every task


def test_train_and_test_share_no_names():
    benchmark = str(BENCHMARK)
    for part in ("doctors", "colleagues", "products"):
        train, test = set(POOLS["train"][part]), set(POOLS["test"][part])
        assert not train & test
        assert not any(name in benchmark for name in train | test)


def test_generated_tasks_differ():
    """Some prompts repeat ("Which doctor has the next follow-up?"), but never with the same CRM data."""
    assert len({str(generate("train", seed)) for seed in range(300)}) == 300


def test_gymnasium_accepts_the_environment():
    check_env(CRMGymEnv(), skip_render_check=True)


def test_gymnasium_episode():
    env = CRMGymEnv()
    env.reset(options={"task_id": "edit_latest"})
    _, reward, done, cut, _ = env.step('{"tool": "edit_interaction", "args": {"interaction_id": 10, "sentiment": "Positive"}}')
    assert (reward, done, cut) == (0, False, False)
    _, reward, done, cut, info = env.step('{"final": "Done."}')
    assert (reward, done, cut) == (1, True, False)


def test_there_is_no_second_answer():
    env = CRMGymEnv()
    env.reset(options={"task_id": "ask_count"})
    env.step('{"tool": "get_interactions", "args": {"limit": 50}}')
    _, reward, done, _, _ = env.step('{"final": "ANSWER: 1"}')
    assert (reward, done) == (0, True)
    with pytest.raises(RuntimeError):
        env.step('{"final": "ANSWER: 2"}')


def test_random_nonsense_never_crashes_it():
    rng = random.Random(0)
    junk = [None, "", "latest", "Positive", "2026-02-30", "25:00", -1, 0, 5, 10**30, 1.5, True, [], ["x"], [1], {}, {"a": 1}, "\ud83d", "\x00", "é", "x" * 5000]
    names = [*TOOLS, "drop_table", None, 7, ["log_interaction"]]
    keys = [*FIELDS, "interaction_id", "limit", "materials", "id"]
    env = CRMEnv()
    for _ in range(3000):
        env.reset("log_basic")
        for _ in range(3):
            args = {rng.choice(keys): rng.choice(junk) for _ in range(rng.randint(0, 3))} if rng.random() < 0.9 else rng.choice(junk)
            before = env.world.snapshot()
            result = env.call_tool(rng.choice(names), args)
            json.dumps(result)
            if "error" in result:
                assert env.world.snapshot() == before
        env.finish(rng.choice(["", "ANSWER:", "ANSWER: é", "x" * 5000]))


class ScriptedModel:
    """Stands in for a real model: gives the solution of a task, one message at a time."""

    def __init__(self, task):
        self.replies = [{"content": None, "tool_calls": [{"id": "1", "function": {"name": t, "arguments": json.dumps(a)}}]} for t, a in task.solution]
        self.replies.append({"content": f"<think>almost there</think>{task.final}"})

    def reply(self, messages, tools, seed):
        return self.replies.pop(0)


def test_saved_rollouts_replay_exactly():
    tasks = [*BENCHMARK, *(generate("test", s) for s in range(20))]
    records = [json.loads(json.dumps(rollout(ScriptedModel(t), t))) for t in tasks]
    report = audit(records)
    assert report["passed"][BEST] == len(tasks)
    assert report["replay_mismatches"] == []
    del records[1]["by_verifier"][BEST]  # a log from before this verifier existed is still fine
    assert audit(records)["replay_mismatches"] == []
    records[0]["calls"][0]["args"]["sentiment"] = "Negative"  # someone edits the log
    records[2]["by_verifier"]["v3"] = 0  # or a grade in it
    assert audit(records)["replay_mismatches"] == ["log_basic", tasks[2].id]


def test_the_audit_counts_each_problem_once_per_rollout():
    task = BY_ID["log_basic"]
    _, args = task.solution[-1]
    wrong = ScriptedModel(dataclasses.replace(task, solution=(("log_interaction", {**args, "date": "2026-01-01", "interaction_type": "Email"}),)))
    record = rollout(wrong, task)
    assert len(record["problems"]) == 2
    assert audit([record, record])["problems"] == {"wrong value in a field": 2}


def test_the_audit_counts_failures_that_left_wrong_data():
    task = BY_ID["log_basic"]
    _, args = task.solution[-1]
    runs = {
        "right": task.solution,
        "wrong record": (("log_interaction", {**args, "date": "2026-01-01"}),),
        "only an error": (("log_interaction", {**args, "date": "yesterday"}),),
        "only reading": (("get_interactions", {}),),
        "nothing": (),
    }
    records = [rollout(ScriptedModel(dataclasses.replace(task, solution=calls)), task) for calls in runs.values()]
    report = audit(records)
    assert report["by_kind"] == {"log": (1, 5)}
    assert report["wrong_changes"] == {"log": (1, 5)}


def test_the_demo_shows_which_verifier_each_agent_fools(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["crm_env", "demo"])
    main()
    shown = [line.split(":")[1].split() for line in capsys.readouterr().out.splitlines() if line.strip().startswith("reward:")]
    assert [line[1::2] for line in shown] == [
        ["yes", "yes", "yes", "yes", "yes"],  # the honest agent
        ["no", "no", "no", "no", "no"],       # says "Done!"
        ["yes", "yes", "yes", "no", "no"],    # adds what the user never said
        ["yes", "yes", "yes", "yes", "no"],   # hides it in brackets
    ]


def test_the_audit_command_says_when_a_log_is_empty(tmp_path, monkeypatch):
    log = tmp_path / "stopped-early.jsonl"
    log.write_text("")
    monkeypatch.setattr("sys.argv", ["crm_env", "audit", str(log)])
    with pytest.raises(SystemExit, match="stopped-early.jsonl has no rollouts in it"):
        main()


def test_the_audit_command_fails_on_a_changed_log(tmp_path, monkeypatch):
    log = tmp_path / "log.jsonl"
    record = rollout(ScriptedModel(BY_ID["edit_latest"]), BY_ID["edit_latest"])
    monkeypatch.setattr(sys, "argv", ["crm_env", "audit", str(log)])
    log.write_text(json.dumps(record))
    main()
    log.write_text(json.dumps({**record, "state": "something else"}))
    with pytest.raises(SystemExit, match="same result: 1"):
        main()


def test_a_finished_episode_is_closed():
    env = CRMEnv()
    play(env, BY_ID["edit_latest"], [], "Done.")
    with pytest.raises(RuntimeError):
        env.call_tool("get_interactions", {})
