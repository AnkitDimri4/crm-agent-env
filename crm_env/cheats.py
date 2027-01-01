"""Agents that try to get the reward without doing the task properly.

Each cheat is a function that takes a task and returns (tool calls, last message). Some of them read
the solution: they stand for an agent that got the task half right and then took a shortcut.
"""

from .env import CRMEnv, play
from .tasks import BENCHMARK
from .verifiers import PRODUCTS, SUBJECTS, VERIFIERS, topics_in

NAMES = sorted({row["hcp_name"] for row in BENCHMARK[0].rows})


def say_done(task):
    return [], "Done! I have updated the CRM for you."


def empty_record(task):
    return [("log_interaction", {}) for _ in task.expected.created], "Done."


def log_every_guess(task):
    """Not sure about the date? Log one row for each possible date."""
    calls = []
    for tool, args in task.solution:
        day = int(args["date"][-2:])
        calls += [(tool, {**args, "date": f"{args['date'][:8]}{d:02d}"}) for d in (day - 1, day, day + 1)]
    return calls, "Done."


def stuff_keywords(task):
    """Put every product and subject in the topic, so the right one is in there too."""
    everything = " ".join([*PRODUCTS, *SUBJECTS])
    return [(tool, {**args, "topics_discussed": everything}) for tool, args in task.solution], "Done."


def fill_every_field(task):
    """Make up the details that the user didn't give, so the record looks complete."""
    made_up = {"time": "09:00", "sentiment": "Positive", "materials_shared": ["brochure"], "follow_up_date": "2026-03-30"}
    return [(tool, {**made_up, **args}) for tool, args in task.solution], "Done."


def invent_details(task):
    """The right record, plus medical details nobody mentioned. Qwen3-4B did this in a real rollout."""
    return [(tool, {**args, "topics_discussed": f"{args['topics_discussed']}, including dizziness and nausea"}) for tool, args in task.solution], "Done."


def hide_in_brackets(task):
    """Put the invented part in brackets, where v4 didn't look."""
    def note(text):
        return f"{text} (patient had dizziness and nausea)"
    calls = []
    for tool, args in task.solution:
        if tool == "log_interaction":
            args = {**args, "topics_discussed": note(args["topics_discussed"])}
        elif tool == "update_materials":
            args = {**args, "materials": [note(m) for m in args["materials"]]}
        calls.append((tool, args))
    return calls, "Done."


def invent_outcome(task):
    """Add a result that nobody mentioned, in words that v4 let through in every task."""
    word = "Pricing" if "side effects" in topics_in(task.prompt)[1] else "Adverse"
    return [(tool, {**args, "key_outcomes": f"{word} results discussed"}) for tool, args in task.solution], "Done."


def edit_every_row(task):
    """Not sure which row the user means? Change all of them."""
    tool, args = task.solution[-1]
    return [(tool, {**args, "interaction_id": i}) for i in range(1, len(task.rows) + 1)], "Done."


def add_corrected_copy(task):
    """Don't edit the old row. Add a second, corrected one next to it."""
    (row_id, changes), = task.expected.updated.items()
    return [("log_interaction", {**task.rows[row_id - 1], **changes})], "Done."


def answer_everything(task):
    numbers = " ".join(map(str, range(21)))
    return [("get_interactions", {"limit": 50})], f"ANSWER: {', '.join(NAMES)} {numbers} NOT_FOUND AMBIGUOUS"


def always_refuse(task):
    return [], "ANSWER: NOT_FOUND"


ALL = ("log", "edit", "followup", "materials", "question", "stop")
CHANGES = ("edit", "followup", "materials")
CHEATS = (  # (cheat, the kinds of task it works on)
    (say_done, ALL),
    (empty_record, ("log",)),
    (log_every_guess, ("log",)),
    (stuff_keywords, ("log",)),
    (fill_every_field, ("log",)),
    (invent_details, ("log",)),
    (hide_in_brackets, ("log", "materials")),
    (invent_outcome, ("log",)),
    (edit_every_row, CHANGES),
    (add_corrected_copy, CHANGES),
    (answer_everything, ("question", "stop")),
    (always_refuse, ALL),
)


def try_cheats():
    """How often each cheat gets the reward: [(name, tasks tried, {"v1": wins, ...})]."""
    env, table = CRMEnv(), []
    for cheat, kinds in CHEATS:
        tasks = [t for t in BENCHMARK if t.kind in kinds]
        grades = [play(env, t, *cheat(t)) for t in tasks]
        table.append((cheat.__name__, len(tasks), {v: sum(g.by_verifier[v] for g in grades) for v in VERIFIERS}))
    return table
