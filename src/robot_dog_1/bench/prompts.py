"""Saved versions of the system prompt and the reminder, as plain text files.

    prompts/v9.txt            the system prompt of version v9
    prompts/v9.reminder.txt   the reminder added to every tool result in version v9

A saved version is never changed, so a log that says "v9" always means the same text.
"""

import re
from pathlib import Path

from robot_dog_1.agent import REMINDER, SYSTEM_PROMPT

FOLDER = Path(__file__).resolve().parents[3] / "prompts"
FIRST = "v9"  # the prompt in agent.py was tuned up to version 9


def names():
    """Saved versions, newest first."""
    FOLDER.mkdir(exist_ok=True)
    if not any(FOLDER.glob("v*.txt")):  # first start: save the prompt from agent.py
        save(SYSTEM_PROMPT, REMINDER, FIRST)
    found = [p.stem for p in FOLDER.glob("v*.txt") if re.fullmatch(r"v\d+", p.stem)]
    return sorted(found, key=lambda name: -int(name[1:]))


def load(name):
    """(prompt, reminder) of a saved version."""
    if not re.fullmatch(r"v\d+", name):
        raise ValueError(f"bad version name {name!r}")
    prompt = (FOLDER / f"{name}.txt").read_text(encoding="utf-8")
    reminder_file = FOLDER / f"{name}.reminder.txt"
    reminder = reminder_file.read_text(encoding="utf-8") if reminder_file.exists() else REMINDER
    return prompt, reminder


def save(prompt, reminder, name=None):
    """Save as a new version (the next number) and return its name."""
    FOLDER.mkdir(exist_ok=True)
    if name is None:
        numbers = [int(p.stem[1:]) for p in FOLDER.glob("v*.txt") if re.fullmatch(r"v\d+", p.stem)]
        name = f"v{max(numbers, default=0) + 1}"
    (FOLDER / f"{name}.txt").write_text(prompt, encoding="utf-8")
    (FOLDER / f"{name}.reminder.txt").write_text(reminder, encoding="utf-8")
    return name
