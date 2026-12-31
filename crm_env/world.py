"""The CRM that the agent works in: one SQLite table and five tools.

The table and the tool names come from my HCP CRM (FastAPI + LangGraph + PostgreSQL).
Every episode gets its own in-memory database, so nothing can carry over between episodes.
Nothing in this file reads the clock, the network or a random number.
"""

import datetime as dt
import hashlib
import json
import re
import sqlite3

FIELDS = (
    "hcp_name", "interaction_type", "date", "time", "attendees", "topics_discussed",
    "materials_shared", "sentiment", "follow_up_date", "key_outcomes",
    "follow_up_actions", "ai_suggested_followups",
)
LIST_FIELDS = {"attendees", "materials_shared", "ai_suggested_followups"}
DATE_FIELDS = {"date", "follow_up_date"}
CHOICES = {
    "interaction_type": ("Meeting", "Call", "Email", "Conference"),
    "sentiment": ("Positive", "Neutral", "Negative"),
}
MAX_TEXT = 2000


class ToolError(Exception):
    """A mistake the agent made. It is sent back as text so the agent can try again."""


class World:
    def __init__(self, rows):
        self.db = sqlite3.connect(":memory:", isolation_level=None)
        columns = ", ".join(f"{f} TEXT" for f in FIELDS)
        self.db.execute(f"CREATE TABLE hcp_interactions (id INTEGER PRIMARY KEY AUTOINCREMENT, {columns})")
        for row in rows:
            self._insert(row)

    def close(self):
        self.db.close()

    # ---------- state ----------

    def snapshot(self):
        """The whole table as {id: {field: value}}. The verifier compares two of these."""
        rows = self.db.execute(f"SELECT id, {', '.join(FIELDS)} FROM hcp_interactions ORDER BY id")
        return {row[0]: {f: _load(f, v) for f, v in zip(FIELDS, row[1:])} for row in rows}

    def _insert(self, values):
        marks = ", ".join("?" * len(FIELDS))
        cursor = self.db.execute(
            f"INSERT INTO hcp_interactions ({', '.join(FIELDS)}) VALUES ({marks})",
            [_dump(f, values.get(f)) for f in FIELDS],
        )
        return cursor.lastrowid

    def _update(self, row_id, values):
        for field, value in values.items():
            self.db.execute(f"UPDATE hcp_interactions SET {field} = ? WHERE id = ?", (_dump(field, value), row_id))

    def _find(self, interaction_id):
        """Accept a number, a number in quotes, or "latest", like the original CRM."""
        if interaction_id == "latest":
            newest = self.db.execute("SELECT MAX(id) FROM hcp_interactions").fetchone()[0]
            if newest is None:
                raise ToolError("There are no interactions yet")
            return newest
        if isinstance(interaction_id, str) and re.fullmatch(r"[0-9]{1,9}", interaction_id):
            interaction_id = int(interaction_id)
        if type(interaction_id) is not int:
            raise ToolError('interaction_id must be a number or "latest"')
        if abs(interaction_id) >= 2**63 or not self.db.execute("SELECT 1 FROM hcp_interactions WHERE id = ?", (interaction_id,)).fetchone():
            raise ToolError(f"Interaction {interaction_id} not found")
        return interaction_id

    # ---------- tools ----------

    def call(self, name, args):
        """Run one tool. A bad call returns {"error": ...} and leaves the database as it was."""
        try:
            if not isinstance(name, str) or name not in TOOLS:
                raise ToolError(f"Unknown tool {name!r}. Tools: {', '.join(TOOLS)}")
            if not isinstance(args, dict):
                raise ToolError("Arguments must be a JSON object")
            schema = TOOLS[name]["parameters"]
            unknown = sorted(set(args) - set(schema["properties"]))
            missing = [a for a in schema["required"] if a not in args]
            if unknown:
                raise ToolError(f"Unknown arguments: {', '.join(unknown)}")
            if missing:
                raise ToolError(f"Missing arguments: {', '.join(missing)}")
            return getattr(self, name)(**args)
        except ToolError as error:
            return {"error": str(error)}

    def log_interaction(self, **values):
        clean = {f: check(f, v) for f, v in values.items()}
        return {"message": "Interaction logged", "interaction_id": self._insert(clean)}

    def edit_interaction(self, interaction_id, **values):
        clean = {f: check(f, v) for f, v in values.items()}
        clean = {f: v for f, v in clean.items() if v not in (None, [])}  # empty means "leave as it is"
        row_id = self._find(interaction_id)
        if not clean:
            raise ToolError("Give at least one field to change")
        self._update(row_id, clean)
        return {"message": "Interaction updated", "interaction_id": row_id}

    def add_followup(self, interaction_id, follow_up_date):
        date = check("follow_up_date", follow_up_date)
        row_id = self._find(interaction_id)
        self._update(row_id, {"follow_up_date": date})
        return {"message": "Follow-up updated", "interaction_id": row_id, "follow_up_date": date}

    def update_materials(self, interaction_id, materials):
        items = check("materials_shared", materials)
        row_id = self._find(interaction_id)
        self._update(row_id, {"materials_shared": items})
        return {"message": "Materials updated", "interaction_id": row_id, "materials_shared": items}

    def get_interactions(self, limit=5, hcp_name=None):
        if isinstance(limit, str) and re.fullmatch(r"[0-9]{1,3}", limit):
            limit = int(limit)
        if type(limit) is not int or not 1 <= limit <= 50:
            raise ToolError("limit must be a number from 1 to 50")
        if hcp_name is not None and not isinstance(hcp_name, str):
            raise ToolError("hcp_name must be text")
        rows = [{"id": i, **row} for i, row in reversed(self.snapshot().items())]
        if hcp_name:
            wanted = hcp_name.lower().replace("dr.", "").replace("dr ", "").strip()
            rows = [r for r in rows if wanted in (r["hcp_name"] or "").lower()]
        shown = [{f: v for f, v in r.items() if v not in (None, [])} for r in rows[:limit]]
        return {"total_matches": len(rows), "interactions": shown}


def check(field, value):
    """Clean one value, or raise ToolError with a message the agent can act on."""
    try:
        json.dumps(value, ensure_ascii=False).encode()
    except UnicodeEncodeError:  # half of an emoji, which SQLite can't store
        raise ToolError(f"{field} has broken characters") from None
    if field in LIST_FIELDS:
        if value is None:
            return []
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ToolError(f"{field} must be a list of text values")
        if sum(len(v) for v in value) > MAX_TEXT:
            raise ToolError(f"{field} is too long")
        return [v.strip() for v in value if v.strip()]
    if value is None:
        return None
    if not isinstance(value, str):
        raise ToolError(f"{field} must be text")
    value = value.strip()
    if not value:
        return None
    if len(value) > MAX_TEXT:
        raise ToolError(f"{field} is too long")
    if field in CHOICES and value not in CHOICES[field]:
        raise ToolError(f"{field} must be one of: {', '.join(CHOICES[field])}")
    if field in DATE_FIELDS:
        try:
            if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
                raise ValueError
            dt.date.fromisoformat(value)
        except ValueError:
            raise ToolError(f"{field} must be a real date written as YYYY-MM-DD") from None
    if field == "time" and not re.fullmatch(r"([01][0-9]|2[0-3]):[0-5][0-9]", value):
        raise ToolError("time must be 24-hour HH:MM, for example 15:00")
    return value


def state_hash(snapshot):
    """A short fingerprint of the whole database. The same state gives the same hash on any machine."""
    text = json.dumps(snapshot, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _dump(field, value):
    return json.dumps(value or []) if field in LIST_FIELDS else value


def _load(field, value):
    return json.loads(value) if field in LIST_FIELDS else value


# ---------- what the model is told about the tools ----------

_TEXT = {"type": "string"}
_LIST = {"type": "array", "items": {"type": "string"}}
_ID = {"type": ["integer", "string"], "description": 'The id of the interaction, or "latest" for the newest one'}
_FIELD_SCHEMAS = {
    "hcp_name": {**_TEXT, "description": "Full name of the doctor"},
    "interaction_type": {**_TEXT, "enum": list(CHOICES["interaction_type"])},
    "date": {**_TEXT, "description": "YYYY-MM-DD"},
    "time": {**_TEXT, "description": "24-hour HH:MM"},
    "attendees": {**_LIST, "description": "Other people who joined"},
    "topics_discussed": {**_TEXT, "description": "Short, only what was discussed"},
    "materials_shared": _LIST,
    "sentiment": {**_TEXT, "enum": list(CHOICES["sentiment"])},
    "follow_up_date": {**_TEXT, "description": "YYYY-MM-DD"},
    "key_outcomes": _TEXT,
    "follow_up_actions": _TEXT,
    "ai_suggested_followups": _LIST,
}


def _tool(description, properties, required=()):
    return {
        "description": description,
        "parameters": {"type": "object", "properties": properties, "required": list(required)},
    }


TOOLS = {
    "log_interaction": _tool("Create one new interaction. Leave out any field the user did not give.", _FIELD_SCHEMAS),
    "edit_interaction": _tool(
        "Change fields of one existing interaction. Fields you leave out stay as they are.",
        {"interaction_id": _ID, **_FIELD_SCHEMAS}, ["interaction_id"]),
    "get_interactions": _tool(
        "Read interactions, newest first. Empty fields are not shown.",
        {"limit": {"type": "integer", "description": "How many to return, 1 to 50. Default 5"},
         "hcp_name": {**_TEXT, "description": "Only this doctor (part of the name is enough)"}}),
    "add_followup": _tool(
        "Set the follow-up date of one interaction. Use null to remove it.",
        {"interaction_id": _ID, "follow_up_date": {"type": ["string", "null"], "description": "YYYY-MM-DD or null"}},
        ["interaction_id", "follow_up_date"]),
    "update_materials": _tool(
        "Replace the whole list of materials of one interaction.",
        {"interaction_id": _ID, "materials": _LIST}, ["interaction_id", "materials"]),
}
TOOL_SCHEMAS = [{"type": "function", "function": {"name": name, **spec}} for name, spec in TOOLS.items()]
