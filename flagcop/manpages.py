"""
Read the man pages installed on this machine and pull out every option they document.

BSD and GNU man pages lay options out the same way: the option starts a line after five
spaces ("     -f format", "     -A num, --after-context=num") and its description follows,
indented further. That layout is all the parser relies on.
"""

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from functools import cache

# "     -f format    description..." -> spec "-f format", rest "description..."
OPTION_LINE = re.compile(r"^ {5}(-{1,2}[A-Za-z0-9?@#][^\t]*?)(?:\t+| {2,}|$)(.*)$")
SECTION = re.compile(r"^[A-Z][A-Z ]+$")
DASH_WORD = re.compile(r"(?<![\w-])(--?[A-Za-z][\w-]*)")
# in a synopsis, "-f format" takes an argument and "-FLnq" is a bundle of single-letter flags
SYNOPSIS_FLAG = re.compile(r"(?<![\w-])(--?[A-Za-z0-9][\w-]*)(?:\s+([a-z][\w=.]*))?")


@dataclass
class Option:
    flag: str          # "-f", "--after-context", or a single-dash word like find's "-name"
    argument: str      # "none", "required" (next word or attached), "optional" (attached only)
    text: str          # spec and description, as the man page wrote them


@dataclass
class ManPage:
    command: str
    summary: str                        # the NAME line
    synopsis: str
    options: dict[str, Option] = field(default_factory=dict)
    words: set[str] = field(default_factory=set)      # every long -word / --word the page mentions
    examples: set[str] = field(default_factory=set)   # flags the page's own example commands use
    passages: list[tuple[str, str]] = field(default_factory=list)   # (section, paragraph) outside the option list


def render(command: str) -> str:
    """The man page as plain text, or "" if there is none."""
    environment = {**os.environ, "MANWIDTH": "100", "MANPAGER": "cat", "PAGER": "cat"}
    result = subprocess.run(["man", command], capture_output=True, text=True, env=environment, errors="replace")
    if result.returncode != 0:
        return ""
    return re.sub(".\x08", "", result.stdout)   # drop the overstrike used for bold and underline


def flag_and_argument(item: str) -> tuple[str, str]:
    """'-f format' -> ('-f', 'required'); '-I[FMT]' -> ('-I', 'optional'); '--context[=num]' -> ('--context', 'optional')."""
    first_word = item.split()[0]
    flag = re.match(r"--?[A-Za-z0-9?@#][\w-]*", first_word).group(0)
    if len(item.split()) > 1 or ("=" in first_word and "[" not in first_word):
        return flag, "required"
    if "[" in first_word:
        return flag, "optional"
    return flag, "none"


def add_option(page: ManPage, spec: str, text: str) -> None:
    """One entry can name several spellings: "-A num, --after-context=num"."""
    for item in spec.split(", "):
        if not item.startswith("-"):
            continue
        flag, argument = flag_and_argument(item)
        existing = page.options.get(flag)
        if existing:   # date documents "-r seconds" and "-r filename" separately
            existing.text += "\n" + text
            continue
        page.options[flag] = Option(flag, argument, text)


def section_text(lines: list[str], name: str) -> str:
    """The lines under a heading such as NAME or SYNOPSIS, joined."""
    collected = []
    inside = False
    for line in lines:
        if SECTION.match(line):
            inside = line.strip() == name
            continue
        if inside and line.strip():
            collected.append(line.strip())
    return " ".join(collected)


def parse(command: str, text: str) -> ManPage:
    """
    Options become entries; every other paragraph is kept as a passage, because format
    specifiers (stat's %z), date arithmetic and EXAMPLES live outside the option list.
    """
    lines = text.splitlines()
    page = ManPage(command, section_text(lines, "NAME"), section_text(lines, "SYNOPSIS"))
    page.words = {word for word in DASH_WORD.findall(text) if len(word) > 2}
    section, spec, body, paragraph = "", None, [], []
    for line in lines:
        if SECTION.match(line):
            spec = flush_option(page, spec, body)
            flush_passage(page, section, paragraph)
            section = line.strip()
            continue
        match = OPTION_LINE.match(line)
        if match:
            flush_option(page, spec, body)
            flush_passage(page, section, paragraph)
            spec, body = match.group(1).strip(), [match.group(1).strip(), match.group(2).strip()]
            continue
        if spec and (line.startswith(("\t", " " * 6)) or not line.strip()):
            body.append(line.strip())       # the option's description continues
            continue
        spec = flush_option(page, spec, body)
        if section in ("NAME", "SYNOPSIS"):
            continue
        if line.strip():
            paragraph.append(line.strip())
        else:
            flush_passage(page, section, paragraph)
    flush_option(page, spec, body)
    flush_passage(page, section, paragraph)
    for flag, argument in synopsis_options(page.synopsis):
        page.options.setdefault(flag, Option(flag, argument, f"{flag} (listed in the synopsis)"))
    page.examples = example_flags(command, lines)
    return page


def flush_option(page: ManPage, spec: str | None, body: list[str]) -> None:
    """Store the option being read, if any. Returns None so callers can reset spec in one line."""
    if spec:
        add_option(page, spec, " ".join(part for part in body if part))
    body.clear()
    return None


def flush_passage(page: ManPage, section: str, paragraph: list[str]) -> None:
    if paragraph:
        page.passages.append((section, " ".join(paragraph)))
    paragraph.clear()


def bundle_letters(bundle: str) -> list[tuple[str, str]]:
    return [("-" + letter, "none") for letter in bundle[1:]]


def synopsis_options(synopsis: str) -> list[tuple[str, str]]:
    """(flag, argument) pairs from a synopsis such as "awk [ -F fs ] [ -v var=value ]"."""
    found = []
    for match in SYNOPSIS_FLAG.finditer(synopsis):
        flag, argument = match.group(1), match.group(2)
        if not flag.startswith("--") and len(flag) > 2:
            found.extend(bundle_letters(flag))
            continue
        found.append((flag, "required" if argument else "none"))
    return found


def example_flags(command: str, lines: list[str]) -> set[str]:
    """Flags in lines that run the command itself, e.g. find's "-o" appears only in its EXAMPLES."""
    flags = set()
    for line in lines:
        if line.strip().startswith(command + " "):
            flags.update(DASH_WORD.findall(line))
    return flags


@cache
def man_page(command: str) -> ManPage | None:
    """Parsed man page for an installed command, or None if it is not installed or has no page."""
    if shutil.which(command) is None:
        return None
    text = render(command)
    return parse(command, text) if text else None
