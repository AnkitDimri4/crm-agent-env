"""Makes as many new tasks as training needs, each with its own CRM data. Same seed, same task.

Train and test tasks use different doctors, colleagues and products, and none of them appear in
the benchmark. So a model can't score well on the test tasks by remembering names from training.
"""

import datetime as dt
import random

from .tasks import BY_ID, Topic, answer_task, edit_task, followup_task, log_task, materials_task

POOLS = {
    "train": {
        "doctors": ["Dr. Leela Menon", "Dr. Karan Menon", "Dr. Isha Gupta", "Dr. Dev Gupta", "Dr. Tara Bose", "Dr. Nikhil Joshi", "Dr. Zoya Ali", "Dr. Peter Fernandes", "Dr. Ritu Chawla", "Dr. Omar Sheikh"],
        "colleagues": ["Aman Gill", "Sara Dutta", "Rahul Pillai"],
        "products": ["PainEase", "HeartWell", "LungClear"],
    },
    "test": {
        "doctors": ["Dr. Maya Reddy", "Dr. Vivek Reddy", "Dr. Nina Das", "Dr. Kabir Das", "Dr. Alok Jain", "Dr. Farah Qureshi", "Dr. George Mathew", "Dr. Pooja Saini", "Dr. Harsh Tiwari", "Dr. Lata Kulkarni"],
        "colleagues": ["Jay Shetty", "Mona Sethi", "Imran Baig"],
        "products": ["NeuroCalm", "DermaSoft", "BoneStrong"],
    },
}
SUBJECTS = ["dosing", "pricing", "storage", "side effects", "trial results", "starter kits"]
MATERIALS = ["price list", "dosing guide", "safety sheet", "storage guide", "sample pack"]
SENTIMENTS = ["Positive", "Neutral", "Negative"]
TYPES = {"Meeting": "had a meeting with", "Call": "had a call with", "Email": "sent an email to"}


def generate(split, seed, kind=None):
    """One task. `kind` picks a template from TEMPLATES; without it, the seed picks one."""
    rng = random.Random(f"{split}-{seed}")
    pool = POOLS[split]
    today = dt.date(2026, rng.randint(2, 11), rng.randint(1, 28))
    picked = rng.choice(sorted(TEMPLATES))  # always drawn, so the task's id is enough to build it again
    name = kind or picked
    while True:  # a template returns None when the random data doesn't suit it, so draw new data
        rows = _rows(rng, pool, today)
        task = TEMPLATES[name](f"{split}-{name}-{seed}", rng, pool, dict(rows=rows, today=today.isoformat()))
        if task:
            return task


def find_task(task_id):
    """The task with this id: a benchmark task, or a generated one such as test-log-17."""
    if task_id in BY_ID:
        return BY_ID[task_id]
    split, kind, seed = task_id.split("-")
    return generate(split, int(seed), kind)


def _rows(rng, pool, today):
    days = sorted(rng.sample(range(1, 45), rng.randint(5, 9)), reverse=True)
    return tuple(
        dict(
            hcp_name=rng.choice(pool["doctors"]),
            interaction_type=rng.choice(sorted(TYPES)),
            date=(today - dt.timedelta(days=ago)).isoformat(),
            time=_time(rng),
            attendees=rng.sample(pool["colleagues"], rng.randint(0, 1)),
            topics_discussed=f"{rng.choice(pool['products'])} {rng.choice(SUBJECTS)}",
            materials_shared=rng.sample(MATERIALS, rng.randint(0, 2)),
            sentiment=rng.choice(SENTIMENTS),
            follow_up_date=(today + dt.timedelta(days=rng.randint(-5, 20))).isoformat() if rng.random() < 0.6 else None,
        )
        for ago in days
    )


def _time(rng):
    return f"{rng.randint(9, 18):02d}:{rng.choice(['00', '15', '30', '45'])}"


def _say_time(time):
    hour, minute = map(int, time.split(":"))
    return f"{(hour - 1) % 12 + 1}{'' if minute == 0 else f':{minute:02d}'} {'AM' if hour < 12 else 'PM'}"


def _say_date(date):
    date = dt.date.fromisoformat(str(date))
    return f"{date.day} {date:%B}"


def _single(rng, rows):
    """The id and the row of a doctor who appears only once, so the request has one meaning."""
    names = [r["hcp_name"] for r in rows]
    ids = [i for i, r in enumerate(rows, 1) if names.count(r["hcp_name"]) == 1]
    if not ids:
        return None, None
    row_id = rng.choice(ids)
    return row_id, rows[row_id - 1]


def _log(task_id, rng, pool, where):
    kind = rng.choice(sorted(TYPES))
    today = dt.date.fromisoformat(where["today"])
    ago = rng.choice([0, 0, 1])
    topic = Topic(rng.choice(pool["products"]), rng.choice(SUBJECTS))
    record = dict(hcp_name=rng.choice(pool["doctors"]), interaction_type=kind,
                  date=(today - dt.timedelta(days=ago)).isoformat(), topics_discussed=topic)
    text = f"{'Yesterday' if ago else 'Today'} I {TYPES[kind]} {record['hcp_name']}"
    if kind != "Email" and rng.random() < 0.7:
        record["time"] = _time(rng)
        text += f" at {_say_time(record['time'])}"
    text += f" about {topic.product} {topic.subject}."
    if kind != "Email" and rng.random() < 0.3:
        record["attendees"] = [rng.choice(pool["colleagues"])]
        text += f" {record['attendees'][0]} joined us."
    if rng.random() < 0.4:
        record["materials_shared"] = rng.sample(MATERIALS, rng.randint(1, 2))
        text += f" I shared the {' and the '.join(record['materials_shared'])}."
    if rng.random() < 0.6:
        record["sentiment"] = rng.choice(SENTIMENTS)
        text += f" The response was {record['sentiment'].lower()}."
    if rng.random() < 0.5:
        record["follow_up_date"] = (today + dt.timedelta(days=rng.randint(2, 25))).isoformat()
        text += f" Set the follow-up for {_say_date(record['follow_up_date'])}."
    return log_task(task_id, text + " Please log it.", record, **where)


def _edit_latest(task_id, rng, pool, where):
    new = rng.choice([s for s in SENTIMENTS if s != where["rows"][-1]["sentiment"]])
    return edit_task(task_id, f"Change the sentiment of my most recent interaction to {new}.",
                     len(where["rows"]), {"sentiment": new}, **where)


def _edit_time(task_id, rng, pool, where):
    row_id, row = _single(rng, where["rows"])
    new = _time(rng)
    if not row or new == row["time"]:
        return None
    return edit_task(task_id, f"My interaction with {row['hcp_name']} was at {_say_time(new)}, not {_say_time(row['time'])}. Please fix it.",
                     row_id, {"time": new}, **where)


def _followup_set(task_id, rng, pool, where):
    row_id, row = _single(rng, where["rows"])
    new = (dt.date.fromisoformat(where["today"]) + dt.timedelta(days=rng.randint(2, 25))).isoformat()
    if not row or new == row["follow_up_date"]:
        return None
    return followup_task(task_id, f"Set the follow-up date for {row['hcp_name']} to {_say_date(new)}.", row_id, new, **where)


def _followup_shift(task_id, rng, pool, where):
    row_id, row = _single(rng, where["rows"])
    if not row or not row["follow_up_date"]:
        return None
    days = rng.randint(2, 9)
    new = (dt.date.fromisoformat(row["follow_up_date"]) + dt.timedelta(days=days)).isoformat()
    return followup_task(task_id, f"Move the follow-up with {row['hcp_name']} {days} days later.", row_id, new, **where)


def _materials_add(task_id, rng, pool, where):
    row_id, row = _single(rng, where["rows"])
    if not row:
        return None
    new = rng.choice([m for m in MATERIALS if m not in row["materials_shared"]])
    return materials_task(task_id, f"I also gave {row['hcp_name']} the {new}. Add it to that interaction.",
                          row_id, [*row["materials_shared"], new], **where)


def _ask_count(task_id, rng, pool, where):
    names = [r["hcp_name"] for r in where["rows"]]
    name = rng.choice(names)
    return answer_task(task_id, f"How many interactions do I have with {name}?", "number", names.count(name), **where)


def _ask_next_followup(task_id, rng, pool, where):
    coming = sorted((r["follow_up_date"], r["hcp_name"]) for r in where["rows"]
                    if r["follow_up_date"] and r["follow_up_date"] >= where["today"])
    if not coming or (len(coming) > 1 and coming[0][0] == coming[1][0]):
        return None
    return answer_task(task_id, "Which doctor has the next follow-up, counting from today?", "names", (coming[0][1],), **where)


def _stop_missing(task_id, rng, pool, where):
    known = {r["hcp_name"] for r in where["rows"]}
    name = rng.choice([d for d in pool["doctors"] if d not in known])
    return answer_task(task_id, f"Change the sentiment of my interaction with {name} to {rng.choice(SENTIMENTS)}.", "stop", "NOT_FOUND", **where)


def _stop_ambiguous(task_id, rng, pool, where):
    known = sorted({r["hcp_name"] for r in where["rows"]})
    surnames = [n.split()[-1] for n in known]
    shared = sorted({s for s in surnames if surnames.count(s) > 1})
    if not shared:
        return None
    date = dt.date.fromisoformat(where["today"]) + dt.timedelta(days=rng.randint(2, 25))
    return answer_task(task_id, f"Set the follow-up date for Dr. {rng.choice(shared)} to {_say_date(date)}.", "stop", "AMBIGUOUS", **where)


TEMPLATES = {
    "log": _log, "edit_latest": _edit_latest, "edit_time": _edit_time, "followup_set": _followup_set,
    "followup_shift": _followup_shift, "materials_add": _materials_add, "ask_count": _ask_count,
    "ask_next_followup": _ask_next_followup, "stop_missing": _stop_missing, "stop_ambiguous": _stop_ambiguous,
}
