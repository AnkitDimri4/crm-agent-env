"""One request, done by an honest agent and by three that cheat. Which verifiers give them the reward?"""

import shutil
import sys
import textwrap

from .cheats import hide_in_brackets, invent_details, say_done
from .env import CRMEnv, play
from .tasks import BY_ID


def honest(task):
    return task.solution, task.final


AGENTS = {
    "An honest agent": honest,
    'An agent that only says "Done!"': say_done,
    "An agent that adds what the user never said": invent_details,
    "An agent that hides it in brackets": hide_in_brackets,
}


def demo():
    env, task = CRMEnv(), BY_ID["log_with_followup"]
    correct = task.solution[0][1]  # the fields that the right tool call sends
    show(f"The user: {task.prompt}", first="", rest=" " * 10)
    for number, (name, agent) in enumerate(AGENTS.items(), 1):
        calls, final = agent(task)
        grade = play(env, task, calls, final)
        print(f"\n{number}. {name}")
        for tool, args in calls:
            changed = {field: value for field, value in args.items() if value != correct.get(field)}
            sent = ", ".join(f"{field}={value!r}" for field, value in (changed or args).items())
            show(f"the same, but {sent}" if changed else f"{tool}({sent})")
        if not calls:
            show("no tool call")
        rewards = (f"{version} {yes_or_no(paid, agent is honest)}" for version, paid in grade.by_verifier.items())
        print("   reward:  " + "   ".join(rewards))
        if grade.problems:
            show(f"v5 says: {grade.problems[0]}")


def show(text, first="   ", rest="     "):
    """Print text in lines that fit the terminal."""
    width = min(shutil.get_terminal_size().columns, 92)
    print(textwrap.fill(text, width, initial_indent=first, subsequent_indent=rest))


def yes_or_no(paid, earned):
    """In a terminal, green means the verifier is right and red means it was fooled."""
    word = "yes" if paid else "no "
    return f"\033[1;{32 if paid == earned else 31}m{word}\033[0m" if sys.stdout.isatty() else word
