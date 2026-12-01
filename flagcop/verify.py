"""
Check a shell command against this machine's man pages: is every command installed,
and is every option one its man page documents?

    find_violations("stat -c %s notes.txt")
    -> [Violation(command="stat", flag="-c", reason="not in stat's man page")]

This is deterministic, so it catches invented flags no matter how confident the model was.
"""

import re
import shlex
import shutil
from dataclasses import dataclass

from flagcop.manpages import ManPage, man_page

SEPARATORS = {"|", "||", "&&", ";", ";;", "&", "(", ")", "|&"}
REDIRECTS = {">", ">>", "<", "<<", "<<<", ">&", "<&", "&>", ">|"}
SHELL_WORDS = {"if", "then", "else", "elif", "fi", "for", "while", "until", "do", "done", "case", "esac", "in", "!", "{", "}"}
# built into the shell: their man pages describe a different program, so their flags are not checked
BUILTINS = {"cd", "echo", "printf", "test", "[", "export", "set", "read", "true", "false", "local", "return", "exit", "eval", "source", "."}
# shells document their options in prose, and "sh -c '...'" hides the real command in a string
SHELLS = {"sh", "bash", "zsh", "dash", "ksh"}
# run another command: once their own options end, the rest is a new command to check
WRAPPERS = {"xargs", "sudo", "env", "time", "nice", "nohup", "command", "exec", "timeout"}
FIND_EXEC = {"-exec", "-execdir", "-ok", "-okdir"}
ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


@dataclass
class Violation:
    command: str
    flag: str
    reason: str

    def __str__(self) -> str:
        return f"`{self.command} {self.flag}`: {self.reason}" if self.flag else f"`{self.command}`: {self.reason}"


def tokens_of(command: str) -> list[str]:
    """Shell words, with command substitutions and newlines turned into separators."""
    flattened = re.sub(r"\$\(\(.*?\)\)", "0", command)          # arithmetic $((1+2)) runs no command
    flattened = flattened.replace("$(", " ( ").replace("`", " ; ").replace("\\\n", " ").replace("\n", " ; ")
    lexer = shlex.shlex(flattened, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        return list(lexer)
    except ValueError:            # unbalanced quotes: let the shell report it
        return flattened.split()


def is_grouping(token: str) -> bool:
    """Punctuation runs that open or close a command: "<(" (process substitution), "))", "|&"."""
    return set(token) <= set("();<>|&") and any(character in token for character in "();|&")


def segments_of(tokens: list[str]) -> list[list[str]]:
    """Split on pipes, && and ; so each segment starts with a command; drop redirect targets."""
    segments, current, skip_next = [], [], False
    for token in tokens:
        if skip_next:
            skip_next = False
        elif token in REDIRECTS or re.fullmatch(r"\d?[<>]+&?\d*", token):
            skip_next = not re.search(r"&\d$", token)   # "2>&1" names no file
        elif token in SEPARATORS or is_grouping(token):
            segments.append(current)
            current = []
        else:
            current.append(token)
    segments.append(current)
    return [segment for segment in segments if segment]


def strip_leading(segment: list[str]) -> list[str]:
    """Drop shell keywords and VAR=value prefixes before the command word."""
    if segment[0] in ("for", "case", "select"):   # "for f in a b c" is a loop header, not a command
        return []
    position = 0
    while position < len(segment) and (segment[position] in SHELL_WORDS or ASSIGNMENT.match(segment[position])):
        position += 1
    return segment[position:]


def known(page: ManPage, flag: str) -> bool:
    if flag in page.options or flag in page.examples:
        return True
    # long words the page mentions anywhere (find's "-or", "--version"); single letters must be documented
    return len(flag) > 2 and flag in page.words


def uses_word_flags(page: ManPage) -> bool:
    """find-style commands spell options as single-dash words (-name), never as bundles of letters."""
    return any(len(flag) > 2 and not flag.startswith("--") for flag in page.options)


def check_short_bundle(page: ManPage, token: str) -> tuple[list[str], bool]:
    """
    "-la" is "-l" and "-a"; "-n5" is "-n" with value 5. Returns the first unknown flag (if any)
    and whether the next word is this bundle's argument ("-f" followed by "format").
    """
    letters = token[1:]
    for position, letter in enumerate(letters):
        flag = "-" + letter
        if not known(page, flag):
            return [flag], False
        option = page.options.get(flag)
        if option is None or option.argument != "none":
            # the rest of the bundle is this flag's value (or its arity is unknown, so stop checking)
            attached = letters[position + 1:]
            return [], bool(option) and option.argument == "required" and attached == ""
    return [], False


def check_flag(page: ManPage, token: str) -> tuple[list[str], bool]:
    """Unknown flags in one option word, and whether the next word is its value."""
    flag = token.split("=", 1)[0]
    if known(page, flag):
        option = page.options.get(flag)
        return [], bool(option) and option.argument == "required" and "=" not in token
    if re.fullmatch(r"-\d{1,4}", token):
        return [], False                  # obsolete "-5" counts (head -5); "-1700000000" is not one
    if token.startswith("--") or uses_word_flags(page):
        return [flag], False
    return check_short_bundle(page, token)


def check_segment(segment: list[str]) -> tuple[list[Violation], list[str]]:
    """Violations in one command, plus any command it runs in turn (xargs grep ..., find -exec ...)."""
    segment = strip_leading(segment)
    if not segment or segment[0] in BUILTINS or segment[0] in SHELLS:
        return [], []
    name = segment[0].rsplit("/", 1)[-1]
    page = man_page(name)
    if page is None:
        missing = shutil.which(name) is None
        return ([Violation(name, "", "not installed on this machine")] if missing else []), []

    violations, expects_value = [], False
    for position, token in enumerate(segment[1:], start=1):
        if expects_value:
            expects_value = False
            continue
        if token == "--":
            return violations, []
        if name == "find" and token in FIND_EXEC:
            return violations, segment[position + 1:]
        is_operand = not token.startswith("-") or token == "-"
        if is_operand and name in WRAPPERS and not ASSIGNMENT.match(token):
            return violations, segment[position:]
        if is_operand:
            continue
        unknown, expects_value = check_flag(page, token)
        violations.extend(Violation(name, flag, f"not in {name}'s man page") for flag in unknown)
    return violations, []


def find_violations(command: str) -> list[Violation]:
    pending = segments_of(tokens_of(command))
    violations = []
    while pending:
        found, nested = check_segment(pending.pop(0))
        violations.extend(found)
        if nested:
            pending.append(nested)
    return violations
