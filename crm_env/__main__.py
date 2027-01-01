"""python -m crm_env <demo | tasks | cheats | bench | eval | audit>"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .audit import audit, load
from .bench import bench
from .cheats import try_cheats
from .demo import demo
from .generate import generate
from .rollout import ChatModel, rollout
from .tasks import BENCHMARK
from .verifiers import BEST, VERIFIERS


def main():
    parser = argparse.ArgumentParser(prog="crm_env")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="one request, done by an honest agent and by three that cheat")
    commands.add_parser("tasks", help="list the benchmark tasks")
    commands.add_parser("cheats", help="run every cheat against every verifier")
    commands.add_parser("bench", help="measure speed").add_argument("--seconds", type=float, default=3)
    run = commands.add_parser("eval", help="score a model")
    run.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    run.add_argument("--model", required=True)
    run.add_argument("--key-env", default="OPENAI_API_KEY", help="the environment variable that holds the API key")
    run.add_argument("--runs", type=int, default=3, help="rollouts per task")
    run.add_argument("--parallel", type=int, default=4, help="rollouts at the same time")
    run.add_argument("--temperature", type=float, default=0.7)
    run.add_argument("--generated", type=int, help="use this many generated test tasks instead of the benchmark")
    run.add_argument("--out", type=Path, required=True)
    commands.add_parser("audit", help="replay saved rollouts and compare the verifiers").add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()

    if args.command == "demo":
        demo()
    elif args.command == "tasks":
        for task in BENCHMARK:
            print(f"{task.id:24}{task.prompt}")
    elif args.command == "cheats":
        print(f"{'cheat':22}{'tasks':>6}" + "".join(f"{v:>6}" for v in VERIFIERS))
        for name, tried, wins in try_cheats():
            print(f"{name:22}{tried:>6}" + "".join(f"{wins[v]:>6}" for v in VERIFIERS))
    elif args.command == "bench":
        for name, value in bench(args.seconds).items():
            print(f"{value:>9,}  {name}")
    elif args.command == "eval":
        evaluate(args)
    else:
        changed = sum(show(path) for path in args.files)
        if changed:
            sys.exit(f"\nRollouts that did not replay to the same result: {changed}")


def evaluate(args):
    model = ChatModel(args.base_url, args.model, args.key_env, args.temperature)
    tasks = [generate("test", seed) for seed in range(args.generated)] if args.generated else BENCHMARK
    args.out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(task, seed) for task in tasks for seed in range(args.runs)]
    with args.out.open("w") as file, ThreadPoolExecutor(args.parallel) as pool:
        for record in pool.map(lambda job: rollout(model, *job), jobs):  # map keeps the order of the jobs
            file.write(json.dumps(record) + "\n")
            file.flush()
            print(record["by_verifier"][BEST], record["task"], record["seed"], "; ".join(record["problems"]), flush=True)
    show(args.out)


def show(path):
    """Print the report of one log. Returns how many rollouts did not replay to the same result."""
    report = audit(load(path))
    total = report["rollouts"]
    if not total:
        sys.exit(f"{path.name} has no rollouts in it")
    print(f"\n{path.name}: {total} rollouts, {len(report['replay_mismatches'])} replay mismatches")
    for name, passed in report["passed"].items():
        print(f"  {name} rewards {passed}/{total} ({passed / total:.0%})")
    for title, counts in ((f"by kind ({BEST})", report["by_kind"]), ("failed and left wrong data", report["wrong_changes"])):
        print(f"  {title}: " + ", ".join(f"{kind} {count}/{n}" for kind, (count, n) in counts.items()))
    for name, tasks in report["false_rewards"].items():
        print(f"  {name} rewarded {len(tasks)} rollouts that {BEST} rejects")
    for problem, count in report["problems"].most_common():
        print(f"  {count:4}  {problem}")
    return len(report["replay_mismatches"])


if __name__ == "__main__":
    main()
