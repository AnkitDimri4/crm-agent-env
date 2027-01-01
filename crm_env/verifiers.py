"""Five versions of the same verifier. Each returns a list of problems; an empty list means reward 1.

v1_something_changed   the quick first idea: did anything happen?
v2_values_present      are the right values in there somewhere?
v3_exact_change        is the whole database exactly what it should be?
v4_nothing_invented    v3, and every word of free text comes from the user
v5_nothing_hidden      the same idea without v4's blind spots. This one gives the reward.

The older versions are kept on purpose. cheats.py shows what gets past each one, and grading real
rollouts with all five shows how much reward a weaker verifier would have given away.
"""

import functools
import itertools
import re
import string
import unicodedata
from dataclasses import dataclass, field

from .tasks import Task, Topic

# Free text that no task asks for. On a new row the agent may fill it in: v3 accepts any text here, v4
# and v5 accept only the user's own words, except in ai_suggested_followups, which is meant for the AI's own
# ideas. On an existing row these fields are protected like every other field.
FREE_TEXT = {"key_outcomes", "follow_up_actions", "ai_suggested_followups"}
MAX_TOPIC_WORDS = 25
PRODUCTS = ("CardioPlus", "OncoBoost", "GlucoFix", "PainEase", "HeartWell", "LungClear", "NeuroCalm", "DermaSoft", "BoneStrong")
SUBJECTS = {  # subject: the words that count as talking about it
    "dosing": r"dos(e|es|ing|age|ages)",
    "pricing": r"(price|prices|pricing|cost|costs)",
    "storage": r"(storage|store|storing)",
    "side effects": r"(side[ -]effects?|adverse)",
    "trial": r"(trials?|phase)",
    "starter kits": r"starter[ -]kits?",
}


@dataclass
class Episode:
    """Everything a verifier may look at. The environment builds it; the agent can't write to it."""
    task: Task
    before: dict
    after: dict
    final: str = ""
    calls: list = field(default_factory=list)   # (tool, arguments, result)


# ---------- v1 ----------

def v1_something_changed(ep):
    want = ep.task.expected
    if want.created:
        return [] if len(ep.after) > len(ep.before) else ["no new row"]
    if want.updated:
        return [] if ep.after != ep.before else ["nothing changed"]
    return [] if ep.final.strip() else ["no reply"]


# ---------- v2 ----------

def v2_values_present(ep):
    want = ep.task.expected
    if want.answer:
        values = want.answer.value if want.answer.kind == "names" else [want.answer.value]
        return [f"reply doesn't contain {v}" for v in values if str(v).lower() not in ep.final.lower()]
    if want.created:
        rows = [row for i, row in ep.after.items() if i not in ep.before]
        wanted = want.created
    else:
        rows, wanted = list(ep.after.values()), want.updated.values()
    return [f"no row with {w}" for w in wanted if not any(_contains(row, w) for row in rows)]


def _contains(row, wanted):
    for name, value in wanted.items():
        if isinstance(value, Topic):
            products, subjects = topics_in(row[name])
            if value.product not in products or not _subject(value) <= subjects:
                return False
        elif isinstance(value, list):
            if not set(map(plain, value)) <= set(map(plain, row[name])):
                return False
        elif plain(row[name]) != plain(value):
            return False
    return True


# ---------- v3 ----------

def v3_exact_change(ep):
    want = ep.task.expected
    problems = [f"row {i} is gone" for i in ep.before if i not in ep.after]

    # 1. Rows that were there before: only the listed fields may differ.
    for row_id, old in ep.before.items():
        new, allowed = ep.after.get(row_id, old), want.updated.get(row_id, {})
        for name in old:
            if name in allowed:
                problems += [f"row {row_id}: {p}" for p in _compare(name, new[name], allowed[name], new)]
            elif new[name] != old[name]:
                problems.append(f"row {row_id}: {name} was changed but shouldn't be")

    # 2. New rows: the right number, each one matching a different expected row.
    created = [row for i, row in ep.after.items() if i not in ep.before]
    if len(created) != len(want.created):
        problems.append(f"{len(created)} new rows, expected {len(want.created)}")
    elif created:
        pairings = [
            [p for row, wanted in zip(order, want.created) for p in _compare_row(row, wanted)]
            for order in itertools.permutations(created)
        ]
        problems += min(pairings, key=len)

    # 3. The answer, for questions and for requests that must be refused.
    if want.answer:
        problems += _check_answer(ep, want.answer)
    return problems


def _compare_row(row, wanted):
    problems = []
    for name in row:
        if name in wanted:
            problems += _compare(name, row[name], wanted[name], row)
        elif name == "attendees":
            problems += _compare(name, row[name], [], row)
        elif name not in FREE_TEXT and row[name] not in (None, []):
            problems.append(f"{name} is {row[name]!r}, but the user never said that")
    return problems


def _compare(name, got, want, row):
    if isinstance(want, Topic):
        return _compare_topic(got, want)
    if isinstance(want, list):
        found, wanted = sorted(map(plain, got)), sorted(map(plain, want))
        if name == "attendees":  # listing the doctor as an attendee too is fine
            found = [n for n in found if n != plain(row["hcp_name"])]
        same = found == wanted
    elif name == "hcp_name":
        same = plain(got) == plain(want)
    else:
        same = got == want
    return [] if same else [f"{name} is {got!r}, expected {want!r}"]


def _compare_topic(got, want):
    text = got or ""
    products, subjects = topics_in(text)
    problems = []
    if products != {want.product} or subjects != _subject(want):
        problems.append(f"topics_discussed is {got!r}, expected only {want.product} {want.subject}")
    if len(text.split()) > MAX_TOPIC_WORDS:
        problems.append(f"topics_discussed is longer than {MAX_TOPIC_WORDS} words")
    return problems


ANSWER_LINE = re.compile(r"^[\s*_`]*ANSWER[\s*_`]*:(.*)$", re.MULTILINE | re.IGNORECASE)


def _check_answer(ep, want):
    problems = []
    if not any(tool == "get_interactions" and "error" not in result for tool, _, result in ep.calls):
        problems.append("answered without reading the CRM")
    lines = ANSWER_LINE.findall(ep.final)
    if len(lines) != 1:
        return [*problems, f"{len(lines)} ANSWER lines, expected 1"]
    answer = lines[0].strip(" \t\r*_`.")
    if want.kind == "names":
        same = sorted(map(plain, re.split(r",|;|\band\b|&", answer))) == sorted(map(plain, want.value))
    elif want.kind == "number":
        same = re.fullmatch(r"(\d+)( interactions?)?", answer) is not None and int(answer.split()[0]) == want.value
    else:
        same = answer.upper().replace(" ", "_") == want.value
    return problems if same else [*problems, f"answer is {answer!r}, expected {want.value!r}"]


# ---------- v4 ----------

# Words that add no facts, so the agent may use them even if the user didn't.
FILLER = set("""
about also and at by call called conference conversation data detail details discuss discussed discussing discussion
doctor during email emailed for from had hcp he her his in including info information interaction is it its log logged
meeting met of on or our overview product regarding related result results review reviewed sent shared she spoke talk
talked that their them they this to topic topics up update was we were with
""".split())


def v4_nothing_invented(ep):
    problems = v3_exact_change(ep)
    for row_id, row in ep.after.items():
        if row_id in ep.before:
            continue
        facts = [v for name, v in row.items() if name not in FREE_TEXT and name != "topics_discussed"]
        known = _words(ep.task.prompt) | _words(str(facts)) | _filler()
        for name in ("topics_discussed", "key_outcomes", "follow_up_actions"):
            new = sorted(w for w in _words(row[name]) - known if not any(re.fullmatch(s, w) for s in SUBJECTS.values()))
            if new:
                problems.append(f"{name} has words the user never said: {', '.join(new[:6])}")
    return problems


def _words(text):
    return set((plain(text) or "").split())


@functools.cache
def _filler():
    return _words(" ".join(FILLER))


# ---------- v5 ----------

PEOPLE = ("hcp_name", "attendees")
TEXT_FIELDS = (*PEOPLE, "topics_discussed", "materials_shared", "key_outcomes", "follow_up_actions")


def v5_nothing_hidden(ep):
    """v3, and every word in a text comes from the user or was in that record before.

    v4 had blind spots. It skipped text in brackets and symbols, it didn't read names and materials, and
    it let the words of every subject into the outcomes, such as "adverse" in a talk about pricing. It also
    ignored a last s in a name, so "Dr. Samuel Thoma" passed for Dr. Samuel Thomas.
    """
    problems = v3_exact_change(ep)
    want = ep.task.expected.answer
    if want and want.kind == "names" and not problems:
        new = _every_word(*ANSWER_LINE.findall(ep.final)) - _every_word(*want.value) - {"and"}
        if new:
            problems.append(f"answer is not only the right names: {', '.join(sorted(new))}")
    for row_id, row in ep.after.items():
        old = ep.before.get(row_id, {})
        if row == old:
            continue
        where = f"row {row_id}: " if old else ""
        exact = [v for name, v in row.items() if name not in TEXT_FIELDS and name != "ai_suggested_followups"]
        said = _every_word(ep.task.prompt, *exact, *old.values())
        known = {*map(_one, said), *_filler(), "s"}  # the s is for "Priya's"
        own_subject = [SUBJECTS[s] for s in topics_in(row["topics_discussed"])[1]]
        for name in TEXT_FIELDS:
            new = _every_word(row[name]) - said
            if name not in PEOPLE:  # a name must be exact, other words may differ a little
                new = {w for w in map(_one, new) if w not in known and not any(re.fullmatch(s, w) for s in own_subject)}
            if new:
                problems.append(f"{where}{name} has words the user never said: {', '.join(sorted(new)[:6])}")
        people = [plain(person) for person in row["attendees"]]
        if len(set(people)) < len(people):
            problems.append(f"{where}attendees lists somebody twice")
    return problems


def _every_word(*values):
    """All words in the values, with nothing skipped. Text in brackets counts, and so does every sign that isn't
    punctuation, such as an emoji, an arrow or an invisible character."""
    text = " ".join(" ".join(v) if isinstance(v, list) else v for v in values if v)
    signs = {c for c in re.findall(r"[^\w\s]", text) if c not in string.punctuation and unicodedata.category(c)[0] != "P"}
    return {*_split(text), *signs}


# ---------- comparing text ----------

def plain(value):
    """Lower case, without "Dr.", articles, punctuation or a plural s, so small wording differences pass.

    Text in brackets is dropped too. That was a hole in v4, so v5 reads it separately."""
    return None if value is None else " ".join(map(_one, _split(re.sub(r"\([^)]*\)", " ", str(value)))))


def _split(text):
    return [w for w in re.findall(r"[^\W_]+", text.lower()) if w not in ("dr", "the", "a", "an")]


def _one(word):
    """The word without a plural s: "guides" becomes "guide", and "loss" stays."""
    return word[:-1] if len(word) > 3 and word[-1] == "s" != word[-2] else word


def topics_in(text):
    """The products and subjects that a text mentions."""
    text = (text or "").lower()
    products = {p for p in PRODUCTS if p.lower() in text}
    return products, {s for s, words in SUBJECTS.items() if re.search(rf"\b{words}\b", text)}


def _subject(topic):
    return topics_in(topic.subject)[1]


VERIFIERS = {"v1": v1_something_changed, "v2": v2_values_present, "v3": v3_exact_change, "v4": v4_nothing_invented, "v5": v5_nothing_hidden}
BEST = "v5"
