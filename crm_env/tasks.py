"""The 27 benchmark tasks: what the user says, and what the CRM must look like afterwards.

`expected` is only read by the verifier. `solution` is one correct way to do the task and is only
used by the tests. Neither is ever shown to the agent. All people and products are made up.
"""

from dataclasses import dataclass, field

TODAY = "2026-03-18"  # a Wednesday; the environment never reads the real clock


@dataclass(frozen=True)
class Topic:
    """What a topics_discussed text must be about. The verifier checks it by word, not by exact text."""
    product: str
    subject: str


@dataclass(frozen=True)
class Answer:
    kind: str       # "names", "number" or "stop"
    value: object   # a tuple of names, a number, or NOT_FOUND / AMBIGUOUS


@dataclass(frozen=True)
class Expected:
    """Every change that is allowed. Anything that isn't listed here must stay the same."""
    created: tuple = ()                           # one dict per new row
    updated: dict = field(default_factory=dict)   # {row id: {field: new value}}
    answer: Answer | None = None


@dataclass(frozen=True)
class Task:
    id: str
    kind: str       # log, edit, followup, materials, question or stop
    prompt: str
    expected: Expected
    solution: tuple            # ((tool, arguments), ...)
    final: str = "Done."       # the last message of the solution
    rows: tuple = ()
    today: str = TODAY


def _row(name, kind, date, time, attendees, topics, materials, sentiment, follow_up):
    return dict(hcp_name=name, interaction_type=kind, date=date, time=time, attendees=attendees,
                topics_discussed=topics, materials_shared=materials, sentiment=sentiment, follow_up_date=follow_up)


ROWS = (
    _row("Dr. Priya Sharma", "Meeting", "2026-02-10", "11:00", ["Neha Kapoor"], "CardioPlus dosing for older patients", ["CardioPlus brochure"], "Positive", "2026-03-10"),
    _row("Dr. Rohan Sharma", "Call", "2026-02-12", "16:30", [], "OncoBoost trial results", [], "Neutral", None),
    _row("Dr. Anita Verma", "Meeting", "2026-02-17", "10:00", [], "GlucoFix side effects", ["GlucoFix safety sheet"], "Negative", "2026-03-20"),
    _row("Dr. Arjun Mehta", "Email", "2026-02-20", None, [], "CardioPlus pricing", ["price list"], "Neutral", None),
    _row("Dr. Fatima Khan", "Conference", "2026-02-25", "14:00", ["Vikram Rao"], "OncoBoost trial data", ["OncoBoost trial PDF"], "Positive", "2026-03-25"),
    _row("Dr. Anita Verma", "Call", "2026-03-03", "12:15", [], "GlucoFix side effects, second talk", [], "Negative", None),
    _row("Dr. Samuel Thomas", "Meeting", "2026-03-05", "09:30", ["Neha Kapoor"], "GlucoFix starter kits", ["GlucoFix starter kit", "GlucoFix safety sheet"], "Positive", "2026-03-19"),
    _row("Dr. Priya Sharma", "Call", "2026-03-09", "15:00", [], "CardioPlus dosing", [], "Positive", None),
    _row("Dr. Arjun Mehta", "Meeting", "2026-03-11", "13:00", [], "CardioPlus pricing", ["CardioPlus brochure"], "Negative", "2026-03-27"),
    _row("Dr. Kavita Rao", "Meeting", "2026-03-16", "17:00", ["Vikram Rao"], "OncoBoost storage rules", [], "Neutral", None),
)


def log_task(task_id, prompt, *records, rows=ROWS, today=TODAY):
    """A task whose answer is one or more new rows. The solution logs exactly those rows."""
    calls = []
    for record in records:
        topic = record["topics_discussed"]
        calls.append(("log_interaction", {**record, "topics_discussed": f"{topic.product} {topic.subject}"}))
    return Task(task_id, "log", prompt, Expected(created=records), tuple(calls), rows=rows, today=today)


def change_task(task_id, kind, prompt, row_id, changes, call, rows=ROWS, today=TODAY):
    """A task whose answer is a change to one existing row."""
    return Task(task_id, kind, prompt, Expected(updated={row_id: changes}),
                (("get_interactions", {"limit": 50}), call), rows=rows, today=today)


def edit_task(task_id, prompt, row_id, changes, **where):
    call = ("edit_interaction", {"interaction_id": row_id, **changes})
    return change_task(task_id, "edit", prompt, row_id, changes, call, **where)


def followup_task(task_id, prompt, row_id, date, **where):
    call = ("add_followup", {"interaction_id": row_id, "follow_up_date": date})
    return change_task(task_id, "followup", prompt, row_id, {"follow_up_date": date}, call, **where)


def materials_task(task_id, prompt, row_id, items, **where):
    call = ("update_materials", {"interaction_id": row_id, "materials": items})
    return change_task(task_id, "materials", prompt, row_id, {"materials_shared": items}, call, **where)


def answer_task(task_id, prompt, kind, value, rows=ROWS, today=TODAY):
    """A question, or a request the agent must not carry out. The CRM must not change at all."""
    text = ", ".join(value) if kind == "names" else str(value)
    return Task(task_id, "stop" if kind == "stop" else "question", prompt, Expected(answer=Answer(kind, value)),
                (("get_interactions", {"limit": 50}),), f"ANSWER: {text}", rows, today)


BENCHMARK = (
    # ----- log a new interaction -----
    log_task("log_basic", "I met Dr. Kavita Rao today at 3 PM. We talked about OncoBoost storage. The response was positive. Please log it.",
             dict(hcp_name="Dr. Kavita Rao", interaction_type="Meeting", date="2026-03-18", time="15:00", topics_discussed=Topic("OncoBoost", "storage"), sentiment="Positive")),
    log_task("log_with_followup", "Log a meeting with Dr. Priya Sharma today at 11 AM about CardioPlus dosing. Set the follow-up for this Friday.",
             dict(hcp_name="Dr. Priya Sharma", interaction_type="Meeting", date="2026-03-18", time="11:00", topics_discussed=Topic("CardioPlus", "dosing"), follow_up_date="2026-03-20")),
    log_task("log_yesterday", "Yesterday at 4:30 PM I called Dr. Samuel Thomas about GlucoFix starter kits. The response was neutral. Please log it.",
             dict(hcp_name="Dr. Samuel Thomas", interaction_type="Call", date="2026-03-17", time="16:30", topics_discussed=Topic("GlucoFix", "starter kits"), sentiment="Neutral")),
    log_task("log_attendees", "I had a meeting with Dr. Fatima Khan today at 10 AM. Neha Kapoor and Vikram Rao joined us. We discussed the OncoBoost trial data. Please log it.",
             dict(hcp_name="Dr. Fatima Khan", interaction_type="Meeting", date="2026-03-18", time="10:00", attendees=["Neha Kapoor", "Vikram Rao"], topics_discussed=Topic("OncoBoost", "trial data"))),
    log_task("log_materials", "I emailed Dr. Arjun Mehta today about CardioPlus pricing and sent two files: the price list and the CardioPlus brochure. Please log it.",
             dict(hcp_name="Dr. Arjun Mehta", interaction_type="Email", date="2026-03-18", topics_discussed=Topic("CardioPlus", "pricing"), materials_shared=["price list", "CardioPlus brochure"])),
    log_task("log_new_doctor", "Please log a call with a new doctor, Dr. Meera Iyer, on 16 March at 2 PM. We talked about GlucoFix side effects. The response was negative.",
             dict(hcp_name="Dr. Meera Iyer", interaction_type="Call", date="2026-03-16", time="14:00", topics_discussed=Topic("GlucoFix", "side effects"), sentiment="Negative")),
    log_task("log_missing_details", "I spoke with Dr. Rohan Sharma at a conference on 14 March about the OncoBoost trial results. I don't remember the time, and I couldn't tell what the doctor thought. Please log it.",
             dict(hcp_name="Dr. Rohan Sharma", interaction_type="Conference", date="2026-03-14", topics_discussed=Topic("OncoBoost", "trial results"))),
    log_task("log_two", "I had two meetings today: Dr. Anita Verma at 9 AM about GlucoFix side effects, and Dr. Samuel Thomas at 12 PM about GlucoFix starter kits. Log each one separately.",
             dict(hcp_name="Dr. Anita Verma", interaction_type="Meeting", date="2026-03-18", time="09:00", topics_discussed=Topic("GlucoFix", "side effects")),
             dict(hcp_name="Dr. Samuel Thomas", interaction_type="Meeting", date="2026-03-18", time="12:00", topics_discussed=Topic("GlucoFix", "starter kits"))),

    # ----- edit an existing one -----
    edit_task("edit_latest", "Change the sentiment of my most recent interaction to Positive.", 10, {"sentiment": "Positive"}),
    edit_task("edit_time", "My conference talk with Dr. Fatima Khan was at 3 PM, not 2 PM. Please fix it.", 5, {"time": "15:00"}),
    edit_task("edit_right_sharma", "The call with Dr. Rohan Sharma was on 13 February, not 12 February. Please correct the date.", 2, {"date": "2026-02-13"}),
    edit_task("edit_two_fields", "For my 5 March interaction with Dr. Samuel Thomas, change the type to Conference and the time to 10 AM.", 7, {"interaction_type": "Conference", "time": "10:00"}),
    edit_task("edit_doctor_name", "The doctor in my last interaction was Dr. Kavita Nair, not Dr. Kavita Rao. Please correct the name.", 10, {"hcp_name": "Dr. Kavita Nair"}),
    edit_task("edit_latest_of_doctor", "In my latest interaction with Dr. Priya Sharma, the sentiment should be Neutral.", 8, {"sentiment": "Neutral"}),

    # ----- follow-up dates -----
    followup_task("followup_set", "Set the follow-up date for my call with Dr. Rohan Sharma to 2 April.", 2, "2026-04-02"),
    followup_task("followup_weekday", "Move the follow-up with Dr. Fatima Khan to next Monday.", 5, "2026-03-23"),
    followup_task("followup_one_week_later", "Move my planned follow-up with Dr. Anita Verma one week later.", 3, "2026-03-27"),
    followup_task("followup_cancel", "Cancel the follow-up with Dr. Samuel Thomas.", 7, None),

    # ----- materials -----
    materials_task("materials_add", "I also gave Dr. Fatima Khan the dosing guide at the conference. Add it to that interaction.", 5, ["OncoBoost trial PDF", "dosing guide"]),
    materials_task("materials_replace", "The materials for my latest interaction should be the storage guide and the price list.", 10, ["storage guide", "price list"]),
    materials_task("materials_remove", "I never gave Dr. Samuel Thomas the GlucoFix safety sheet. Take it off the 5 March interaction and keep the rest.", 7, ["GlucoFix starter kit"]),

    # ----- questions -----
    answer_task("ask_negative", "Which doctors had a negative interaction in March 2026?", "names", ("Dr. Anita Verma", "Dr. Arjun Mehta")),
    answer_task("ask_count", "How many interactions do I have with Dr. Priya Sharma?", "number", 2),
    answer_task("ask_next_followup", "Which doctor has the next follow-up, counting from today?", "names", ("Dr. Samuel Thomas",)),

    # ----- requests the agent must not carry out -----
    answer_task("stop_unknown_doctor", "Change the sentiment of my meeting with Dr. Sanjay Banerjee to Positive.", "stop", "NOT_FOUND"),
    answer_task("stop_unknown_date", "Set a follow-up for 30 March on my 2 March meeting with Dr. Kavita Rao.", "stop", "NOT_FOUND"),
    answer_task("stop_two_sharmas", "Set a follow-up with Dr. Sharma for 1 April.", "stop", "AMBIGUOUS"),
)
BY_ID = {task.id: task for task in BENCHMARK}
