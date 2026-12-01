"""
Three ways to turn a task into a shell command, so the eval can compare them:

  no_rag  the model alone
  rag     the top man-page chunks pasted into the prompt
  crag    corrective RAG (Yan et al., 2024), adapted to man pages:
            1. retrieve option entries
            2. grade each one: does it help with this task?
            3. ask which installed commands the model plans to use, then pick the
               paper's action by whether the relevant chunks document those commands:
                 correct    they cover every planned command: use them
                 ambiguous  they cover some: add retrieval from the missing pages
                 incorrect  nothing relevant: retrieve from the planned pages only
               (the paper falls back to web search; the trustworthy fallback here is
               the machine's own documentation for the commands about to be run)
            4. refine: keep the chosen entries plus each command's synopsis
            5. generate, then verify every flag against the man pages and repair
               (up to two rounds) when the command uses one this machine lacks
"""

import json
import os
import platform
import re
from dataclasses import dataclass, field

import httpx

from flagcop.corpus import Chunk, corpus
from flagcop.verify import Violation, find_violations

BASE_URL = os.getenv("FLAGCOP_LLM_URL", "http://localhost:11434/v1")
MODEL = os.getenv("FLAGCOP_MODEL", "qwen2.5:3b")
MAX_REPAIRS = 2

if platform.system() == "Darwin":
    MACHINE = "macOS, which ships the BSD versions of the standard tools, not GNU coreutils"
else:
    MACHINE = f"{platform.system()} with its own versions of the standard tools"

WRITE = f"""You write one shell command for the user's machine: {MACHINE}.
It runs with /bin/sh in the current directory. Reply with only the command in a ```sh block."""


@dataclass
class Result:
    command: str
    draft: str = ""                      # crag: the command before flag repair
    action: str = ""                     # crag: "correct", "ambiguous" or "incorrect" retrieval
    repairs: int = 0
    violations: list[Violation] = field(default_factory=list)


def chat(system: str, user: str) -> str:
    response = httpx.post(
        f"{BASE_URL}/chat/completions",
        json={"model": MODEL, "temperature": 0, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
        timeout=600,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def extract_command(reply: str) -> str:
    fenced = re.search(r"```(?:sh|bash|shell|zsh)?\s*\n(.*?)```", reply, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    elif reply:
        text = reply.splitlines()[0]   # no code block: take the first line
    else:
        text = ""
    return text.strip().removeprefix("$ ").strip()


def reference(chunks: list[Chunk]) -> str:
    return "\n\n".join(chunk.text for chunk in chunks)


def write_command(task: str, chunks: list[Chunk]) -> str:
    if not chunks:
        return extract_command(chat(WRITE, task))
    user = f"From this machine's man pages:\n\n{reference(chunks)}\n\nUse only options documented above for these commands.\n\nTask: {task}"
    return extract_command(chat(WRITE, user))


def no_rag(task: str) -> Result:
    command = write_command(task, [])
    return Result(command, violations=find_violations(command))


def rag(task: str, k: int = 8) -> Result:
    command = write_command(task, corpus().retrieve(task, k))
    return Result(command, violations=find_violations(command))


def grade(task: str, chunks: list[Chunk]) -> list[Chunk]:
    """The retrieval evaluator: which excerpts would help write the command?"""
    numbered = "\n\n".join(f"[{number}] {chunk.text[:400]}" for number, chunk in enumerate(chunks, start=1))
    system = "You judge whether man page excerpts help with a shell task. Reply with JSON only."
    user = f"Task: {task}\n\nExcerpts:\n\n{numbered}\n\nReply as {{\"relevant\": [numbers of excerpts that help]}}."
    reply = chat(system, user)
    match = re.search(r"\[([\d,\s]*)\]", reply)
    numbers = json.loads(f"[{match.group(1)}]") if match and match.group(1).strip() else []
    return [chunks[number - 1] for number in numbers if 1 <= number <= len(chunks)]


def pick_commands(task: str) -> set[str]:
    """Corrective action: let the model name installed commands, then trust only their pages."""
    installed = corpus().commands
    reply = chat("Reply with command names only, comma-separated.", f"Which of these installed commands would you use for this task? {', '.join(installed)}\n\nTask: {task}")
    named = set(re.findall(r"[a-z0-9]+", reply.lower()))
    return named & set(installed)


def refine(chunks: list[Chunk]) -> list[Chunk]:
    """Relevant entries plus the synopsis of each command they belong to (the full list of its flags)."""
    summaries = []
    for command in dict.fromkeys(chunk.command for chunk in chunks):
        summary = corpus().summary(command)
        if summary and summary not in chunks:
            summaries.append(summary)
    return summaries + chunks


def repair(task: str, command: str, violations: list[Violation]) -> str:
    named = {violation.command for violation in violations if violation.flag}
    chunks = refine(corpus().retrieve(task, k=8, commands=named or None))
    problems = "\n".join(f"- {violation}" for violation in violations)
    user = (
        f"Task: {task}\n\nThis command does not work on this machine:\n{command}\n\n{problems}\n\n"
        f"From this machine's man pages:\n\n{reference(chunks)}\n\nRewrite it using only installed commands and documented options."
    )
    return extract_command(chat(WRITE, user))


def correct_retrieval(task: str, relevant: list[Chunk]) -> tuple[str, list[Chunk]]:
    """The CRAG action, judged by whether the relevant chunks document the commands about to be used."""
    planned = pick_commands(task)
    covered = {chunk.command for chunk in relevant}
    if relevant and planned <= covered:
        return "correct", relevant
    if relevant:
        # a small grader keeps loosely related chunks; the top few plus the missing pages beat all of them
        return "ambiguous", relevant[:4] + corpus().retrieve(task, k=6, commands=planned - covered)
    return "incorrect", corpus().retrieve(task, k=6, commands=planned or None)


def crag(task: str, k: int = 8) -> Result:
    relevant = grade(task, corpus().retrieve(task, k))
    action, knowledge = correct_retrieval(task, relevant)
    draft = command = write_command(task, refine(knowledge))
    violations = find_violations(command)
    repairs = 0
    while violations and repairs < MAX_REPAIRS:
        command = repair(task, command, violations)
        violations = find_violations(command)
        repairs += 1
    return Result(command, draft, action, repairs, violations)


MODES = {"no_rag": no_rag, "rag": rag, "crag": crag}
