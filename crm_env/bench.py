"""How fast the environment is. In RL it runs thousands of times, so it must not slow the GPU down."""

import multiprocessing
import os
import time

from .env import CRMEnv, play
from .tasks import BENCHMARK


def _episodes(seconds):
    env, count, calls, end = CRMEnv(), 0, 0, time.perf_counter() + seconds
    while time.perf_counter() < end:
        task = BENCHMARK[count % len(BENCHMARK)]
        assert play(env, task, task.solution, task.final).reward == 1
        count, calls = count + 1, calls + len(task.solution)
    return count, calls


def bench(seconds=3):
    env, count, start = CRMEnv(), 0, time.perf_counter()
    while time.perf_counter() - start < seconds:
        env.reset(BENCHMARK[count % len(BENCHMARK)])
        count += 1
    episodes, calls = _episodes(seconds)
    workers = os.cpu_count()
    with multiprocessing.Pool(workers) as pool:
        total = sum(n for n, _ in pool.map(_episodes, [seconds] * workers))
    return {
        "resets per second": round(count / seconds),
        "full episodes per second (reset, tool calls, grading)": round(episodes / seconds),
        "tool calls per second inside those episodes": round(calls / seconds),
        f"full episodes per second on {workers} processes": round(total / seconds),
    }
