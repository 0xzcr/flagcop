"""
flagcop: shell commands that only use flags your machine actually has.

    flagcop "print the size of notes.txt in bytes"    corrective RAG over local man pages
    flagcop check "stat -c %s notes.txt"              just verify a command, no model needed
"""

import sys

from flagcop.pipeline import crag
from flagcop.verify import find_violations


def check(command: str) -> int:
    violations = find_violations(command)
    for violation in violations:
        print(violation)
    if not violations:
        print("ok: every command is installed and every flag is in its man page")
    return 1 if violations else 0


def ask(task: str) -> int:
    result = crag(task)
    print(result.command)
    notes = [f"retrieval: {result.action}"]
    if result.repairs:
        notes.append(f"repaired {result.repairs}x from: {result.draft}")
    print("\n" + "; ".join(notes), file=sys.stderr)
    for violation in result.violations:
        print(f"warning, still unverified: {violation}", file=sys.stderr)
    return 1 if result.violations else 0


def main(argv=None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if not args or args[0] in ("-h", "--help"):
        sys.exit(__doc__)
    if args[0] == "check":
        sys.exit(check(" ".join(args[1:])))
    sys.exit(ask(" ".join(args)))


if __name__ == "__main__":
    main()
