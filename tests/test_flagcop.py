"""Tests that need no model: man page parsing, the flag verifier, command extraction."""

import pytest

from flagcop.manpages import flag_and_argument, parse, synopsis_options
from flagcop.pipeline import extract_command
from flagcop.verify import find_violations, segments_of, tokens_of

# a man page in the layout BSD and GNU both use
FAKE_PAGE = """NAME
     frob – frobnicate files

SYNOPSIS
     frob [-ab] [-o file] [--level=n] file ...

DESCRIPTION
     The frob utility frobnicates.

     -a      All of them.
     -o file
             Write to file.
     --level=n, -L n
             How hard to frob.

FORMATS
     z       Size in bytes.

EXAMPLES
     frob -x weird
"""


def test_parse_reads_options_arguments_passages_and_examples():
    page = parse("frob", FAKE_PAGE)
    assert page.summary == "frob – frobnicate files"
    assert page.options["-a"].argument == "none"
    assert page.options["-o"].argument == "required"
    assert page.options["--level"].argument == "required"
    assert page.options["-L"].argument == "required"
    assert "-b" in page.options                      # only in the synopsis bundle "-ab"
    assert ("FORMATS", "z       Size in bytes.") in page.passages   # format specifiers are kept as passages
    sections = [section for section, _ in page.passages]
    assert "FORMATS" in sections and "DESCRIPTION" in sections
    assert "-x" in page.examples


def test_flag_and_argument():
    assert flag_and_argument("-f format") == ("-f", "required")
    assert flag_and_argument("-I[FMT]") == ("-I", "optional")
    assert flag_and_argument("--after-context=num") == ("--after-context", "required")
    assert flag_and_argument("-print0") == ("-print0", "none")


def test_synopsis_options_split_bundles_and_read_arguments():
    awk = dict(synopsis_options("awk [ -F fs ] [ -v var=value ] [ 'prog' | -f progfile ]"))
    assert awk["-F"] == "required" and awk["-v"] == "required" and awk["-f"] == "required"
    stat = dict(synopsis_options("stat [-FLnq] [-f format | -l | -r]"))
    assert stat["-L"] == "none" and stat["-q"] == "none" and stat["-l"] == "none"
    assert stat["-f"] == "required"


def test_segments_split_pipes_substitutions_and_drop_redirect_targets():
    tokens = tokens_of("cat f 2>/dev/null | wc -l <(sort a) && echo $(date +%s)")
    segments = segments_of(tokens)
    assert ["cat", "f", "2"] in segments
    assert ["wc", "-l"] in segments
    assert ["date", "+%s"] in segments


# The rest read this machine's real man pages, so they only run where the BSD tools are.
bsd = pytest.mark.skipif(not find_violations("date -d @0"), reason="needs BSD date (macOS)")


@bsd
@pytest.mark.parametrize("command", [
    "stat -c %s n.txt", "date -d @0", "find . -printf '%s'", "du --max-depth=1 .",
    "tac f", "grep -P '\\d' f", "head -q f", "cp --parents a b", "xargs -0 stat -c %s",
    "date -1700000000 -u",
])
def test_gnu_only_flags_are_caught(command):
    assert find_violations(command)


@bsd
@pytest.mark.parametrize("command", [
    "stat -f %z n.txt", "date -j -v-3d -f %Y-%m-%d 2026-01-10 +%Y-%m-%d", "tail -r f",
    "sed -i '' 's/a/b/' f", "find . -name '*.txt' -exec stat -f '%z %N' {} + | sort -k2",
    "xargs -0 grep -l foo", "awk -F, '{print $2}' f", "for f in *.log; do head -n 2 \"$f\"; done",
    "find . -type f -not -name '*.log' -o -name x", "head -5 f", "x=$((1+2)); echo $x",
    "sh -c 'ls -la'",
])
def test_valid_bsd_commands_pass(command):
    assert find_violations(command) == []


def test_extract_command():
    assert extract_command("Here:\n```sh\nstat -f %z f\n```\nDone.") == "stat -f %z f"
    assert extract_command("$ ls -la") == "ls -la"
    assert extract_command("") == ""
