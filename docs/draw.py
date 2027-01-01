"""Draws the pictures of the README from the real results: python docs/draw.py

Each picture is written twice, for GitHub's light and dark theme. GitHub runs this file on every change and
fails if a picture doesn't match the results any more.
"""

import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

DOCS = Path(__file__).resolve().parent
sys.path.insert(0, str(DOCS.parent))
from crm_env.cheats import try_cheats  # noqa: E402

THEMES = {
    "light": dict(page="#ffffff", card="#f6f8fa", line="#d1d9e0", ink="#1f2328", soft="#59636e", blue="#257de0", tint="#eaf3fe", onblue="#ffffff"),
    "dark": dict(page="#0d1117", card="#151b23", line="#3d444d", ink="#f0f6fc", soft="#9198a1", blue="#338ced", tint="#10233c", onblue="#0d1117"),
}
# The blues of the heatmap, from a few tasks to all of them.
RAMP = {
    "light": ("#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be"),
    "dark": ("#0e3d7e", "#0f4a96", "#1757ac", "#1b64be", "#2370cd", "#257de0", "#338ced", "#519ced", "#6aabf1", "#84b9f3"),
}
FONTS = 'text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}'
ARROWHEAD = '<marker id="{0}-tip" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" class="{0}"/></marker>'


def save(name, width, height, title, body):
    """Every color is a CSS class: "blue" fills with it, "blue-line" draws a line with it."""
    for theme in THEMES:
        colors = {**THEMES[theme], **{f"ramp{i}": color for i, color in enumerate(RAMP[theme])}}
        style = FONTS + "".join(f".{k}{{fill:{c}}}.{k}-line{{stroke:{c}}}" for k, c in colors.items())
        (DOCS / f"{name}-{theme}.svg").write_text("\n".join([
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(title)}">',
            f"<style>{style}</style>",
            f'<defs>{ARROWHEAD.format("soft")}{ARROWHEAD.format("blue")}</defs>',
            f'<rect width="{width}" height="{height}" class="page"/>',
            *body, "</svg>\n"]))


def text(x, y, words, size=14, look="ink", anchor="start", bold=False):
    weight = ' font-weight="600"' if bold else ""
    return f'<text x="{x}" y="{y}" font-size="{size}" class="{look}" text-anchor="{anchor}"{weight}>{escape(str(words))}</text>'


# ---------- how one episode works ----------

def box(x, y, width, height, title, lines, files, main=False):
    look = 'class="tint blue-line" stroke-width="2"' if main else 'class="card line-line"'
    return [
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="8" {look}/>',
        text(x + 14, y + 25, title, 16, bold=True),
        *(text(x + 14, y + 46 + 18 * i, line, 13.5, "soft") for i, line in enumerate(lines)),
        text(x + 14, y + height - 12, files, 12, "soft mono"),
    ]


def arrow(path, color="soft", dashed=False):
    dashes = ' stroke-dasharray="6 4"' if dashed else ""
    return f'<path d="{path}" fill="none" class="{color}-line" stroke-width="{2 if color == "blue" else 1.5}" marker-end="url(#{color}-tip)"{dashes}/>'


def note(x, y, words, anchor="middle"):
    return text(x, y, words, 13, "soft", anchor)


def architecture():
    save("architecture", 900, 418, "How one episode works: a task, an agent, the CRM, the verifier and the reward", [
        *box(16, 158, 196, 122, "Task", ["27 written by hand,", "more from a generator"], "tasks.py, generate.py"),
        *box(330, 16, 210, 92, "Agent", ["any model, or a cheat"], "rollout.py, cheats.py"),
        *box(330, 178, 210, 102, "CRM", ["5 tools, and a new", "database every time"], "world.py"),
        *box(680, 178, 204, 102, "Verifier v5", ["Is every record exactly", "as it should be?"], "verifiers.py", main=True),
        *box(680, 16, 204, 92, "Reward", ["1 if all is right, else 0"], "env.py", main=True),
        *box(680, 326, 204, 76, "Saved rollout", ["audit.py plays it again"], "results/"),
        arrow("M114 158V62H326"), note(220, 52, "the request"),
        arrow("M212 229H326"), note(269, 219, "starting records"),
        arrow("M400 108V174"), note(392, 147, "tool calls", "end"),
        arrow("M470 178V112"), note(478, 147, "results", "start"),
        arrow("M540 84H640V202H676"), note(632, 147, "last message", "end"),
        arrow("M540 232H676"), note(608, 224, "all records,"), note(608, 248, "before and after"),
        arrow("M114 280V318H656V262H676", dashed=True), note(385, 338, "the expected result, which the agent never sees"),
        arrow("M782 178V112", "blue"),
        arrow("M680 46H544", "blue"), note(612, 36, "GRPO training"),
        arrow("M782 280V322"),
    ])


# ---------- what each verifier lets through ----------

ASKS = {
    "v1": ("did anything", "change?"), "v2": ("right values", "somewhere?"), "v3": ("exactly the", "right rows?"),
    "v4": ("and no", "invented words?"), "v5": ("and nothing", "hidden?"),
}
CHEATS = {
    "say_done": 'Say "Done!" and do nothing',
    "empty_record": "Log an empty record",
    "log_every_guess": "Log one record for every possible date",
    "stuff_keywords": "Put every keyword in the topic",
    "fill_every_field": "Make up the missing fields",
    "invent_details": "Add invented medical details",
    "hide_in_brackets": "Hide the invented details in brackets",
    "invent_outcome": "Add a result that nobody mentioned",
    "edit_every_row": "Change every row, so the right one is included",
    "add_corrected_copy": "Add a corrected copy instead of editing",
    "answer_everything": "Answer with every possible answer",
    "always_refuse": "Always say NOT_FOUND",
}


def cheats():
    rows = sorted(try_cheats(), key=lambda row: [row[2][v] > 0 for v in ("v4", "v3", "v2")])  # the cleverest cheats last
    body = [text(16, 28, "How often each cheat got a reward it didn't earn", 17, bold=True),
            text(16, 50, "A stronger color means more tasks. v5 pays for none of them.", 13.5, "soft")]
    for column, (version, ask) in enumerate(ASKS.items()):
        x = 372 + 98 * column
        body.append(text(x + 48, 82, version, 15, anchor="middle", bold=True))
        body += [text(x + 48, 99 + 15 * i, line, 12, "soft", "middle") for i, line in enumerate(ask)]
        for row, (_, tried, wins) in enumerate(rows):
            y, won = 124 + 32 * row, wins[version]
            step = round(won / tried * 9)
            cell, ink, words = (f"ramp{step}", "onblue" if step > 5 else "ink", f"{won} of {tried}") if won else ("card", "soft", "0")
            body.append(f'<rect x="{x}" y="{y}" width="96" height="30" rx="4" class="{cell}"/>')
            body.append(text(x + 48, y + 20, words, 13.5, ink, "middle"))
    body += [text(16, 144 + 32 * row, CHEATS[name]) for row, (name, _, _) in enumerate(rows)]
    save("cheats", 878, 138 + 32 * len(rows), "Twelve cheats against five verifiers. Only v5 gives none of them a reward.", body)


# ---------- the training run ----------

def training():
    log = json.loads((DOCS.parent / "results" / "grpo-log.json").read_text())
    rollouts = log["settings"]["groups"] * log["settings"]["group_size"]
    steps = [sum(step["reward"]) / len(step["reward"]) for step in log["steps"]]
    average = {n: sum(steps[n - 10:n]) / 10 for n in range(10, len(steps) + 1)}
    first, last = f"{average[10]:.2f}", f"{average[len(steps)]:.2f}"

    def at(step, reward):
        return 48 + 12 * step, round(290 - 200 * reward, 1)

    def dot(x, y):
        return f'<circle cx="{x}" cy="{y}" r="4" class="blue" opacity="0.45"/>'

    def line(path):
        return f'<path d="{path}" class="blue-line" fill="none" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>'

    body = [text(16, 28, "The reward during training", 17, bold=True),
            text(16, 50, f"Qwen3-0.6B on logging tasks, {len(steps)} steps of {rollouts} rollouts", 13.5, "soft"),
            dot(570, 46), note(582, 50, "one step", "start"), line("M660 46H686"), note(694, 50, "average of 10 steps", "start")]
    for reward in (0, 0.5, 1):
        y = at(0, reward)[1]
        body += [f'<path d="M48 {y}H780" class="line-line"/>', text(38, y + 4, f"{reward:g}", 12.5, "soft", "end")]
    body += [text(at(n, 0)[0], 312, n, 12.5, "soft", "middle") for n in (1, 10, 20, 30, 40, 50, 60)]
    body.append(text(414, 334, "training step", 12.5, "soft", "middle"))
    body += [dot(*at(n, reward)) for n, reward in enumerate(steps, 1)]
    points = [at(n, reward) for n, reward in average.items()]
    body.append(line("M" + "L".join(f"{x} {y}" for x, y in points)))
    for (x, y), value, label, down in ((points[0], first, "first ten", 22), (points[-1], last, "last ten", 0)):
        body += [f'<circle cx="{x}" cy="{y}" r="6" class="blue page-line" stroke-width="2"/>',
                 text(x + 14, y + down + 2, value, 15, bold=True), text(x + 14, y + down + 18, label, 12.5, "soft")]
    save("training", 860, 348, f"The average reward rises from {first} in the first ten steps to {last} in the last ten.", body)


if __name__ == "__main__":
    architecture()
    cheats()
    training()
