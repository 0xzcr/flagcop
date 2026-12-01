"""
Does the command actually work on this machine?

    python -m eval.run_eval dev            # the split design choices were made on
    python -m eval.run_eval heldout        # the number to trust

Each task runs in a fresh copy of the same fixture files. The model's command and the
reference command both run there, and the task passes when their output matches
(whitespace-normalized). Commands run under macOS sandbox-exec: no network, and no writes
outside the fixture folder.

Reported per mode:
  works        share of commands whose output matches the reference
  bad flags    share of commands using a flag or command this machine does not have
"""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from flagcop.pipeline import MODES
from flagcop.verify import find_violations

TASKS = Path(__file__).parent / "tasks.json"
PROFILE = """(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath "{folder}") (literal "/dev/null") (literal "/dev/stdout") (literal "/dev/stderr") (literal "/dev/tty"))
"""


def make_fixtures(spec: dict) -> Path:
    folder = Path(tempfile.mkdtemp(prefix="flagcop-")).resolve()
    for name, content in spec["files"].items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    for name, stamp in spec["mtimes"].items():   # deepest first is listed last, so parents keep their stamp
        subprocess.run(["touch", "-t", stamp, str(folder / name)], check=True)
    return folder


def run(command: str, spec: dict) -> str:
    """Run in a fresh fixture folder, sandboxed; returns normalized stdout, or an error marker."""
    folder = make_fixtures(spec)
    environment = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(folder), "TZ": "UTC", "LANG": "en_US.UTF-8"}
    try:
        result = subprocess.run(
            ["sandbox-exec", "-p", PROFILE.format(folder=folder), "/bin/sh", "-c", command],
            cwd=folder, env=environment, capture_output=True, text=True, timeout=15, errors="replace",
        )
        output = result.stdout
    except subprocess.TimeoutExpired:
        output = "<timeout>"
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    lines = [" ".join(line.split()) for line in output.splitlines()]
    return "\n".join(line for line in lines if line)


def evaluate(split: str) -> None:
    spec = json.loads(TASKS.read_text())
    tasks = [task for task in spec["tasks"] if task["split"] == split]
    rows = []
    for task in tasks:
        expected = run(task["reference"], spec)
        assert expected and not find_violations(task["reference"]), f"bad reference for {task['id']}"
        rows.append(evaluate_task(task, expected, spec))
    report(split, rows)
    out = Path(__file__).parent / f"results-{split}.json"
    out.write_text(json.dumps(rows, indent=1))


def evaluate_task(task: dict, expected: str, spec: dict) -> dict:
    row = {"id": task["id"], "task": task["task"], "expected": expected}
    for mode, solve in MODES.items():
        result = solve(task["task"])
        row[mode] = {
            "command": result.command,
            "works": run(result.command, spec) == expected,
            "bad_flags": [str(violation) for violation in result.violations],
        }
        if mode == "crag":
            row[mode] |= {"draft": result.draft, "action": result.action, "repairs": result.repairs}
            row[mode]["draft_works"] = run(result.draft, spec) == expected
            row[mode]["draft_bad_flags"] = bool(find_violations(result.draft))
        print(f"{task['id']:<4} {mode:<7} {'PASS' if row[mode]['works'] else 'fail'}  {result.command}", flush=True)
    return row


def report(split: str, rows: list[dict]) -> None:
    total = len(rows)
    print(f"\n{split}: {total} tasks")
    print(f"{'mode':<22}{'works':>8}{'bad flags':>11}")
    for mode in MODES:
        works = sum(row[mode]["works"] for row in rows) / total
        bad = sum(bool(row[mode]["bad_flags"]) for row in rows) / total
        print(f"{mode:<22}{works:>8.0%}{bad:>11.0%}")
    works = sum(row["crag"]["draft_works"] for row in rows) / total
    bad = sum(row["crag"]["draft_bad_flags"] for row in rows) / total
    print(f"{'crag before repair':<22}{works:>8.0%}{bad:>11.0%}")


if __name__ == "__main__":
    for argument in sys.argv[1:] or ["dev"]:
        evaluate(argument)
