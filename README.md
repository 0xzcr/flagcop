# flagcop

Language models learned shell mostly from Linux, so on a Mac they write GNU commands that the BSD tools reject: `stat -c %s`, `date -d yesterday`, `find -printf`, `sed -i 's/a/b/' f`, `tac`. flagcop is **corrective RAG over the man pages installed on your machine**. A model's command has to survive a deterministic check: every command must be installed, and every flag must be one its man page documents.

```console
$ flagcop check "stat -c %s notes.txt | xargs -0 tac"
`stat -c`: not in stat's man page
`tac`: not installed on this machine

$ flagcop "print the modification time of notes.txt as seconds since the epoch"
stat -f %m notes.txt
retrieval: ambiguous
```

`flagcop check` needs no model. Put it in front of any agent that runs shell commands.

## Pipeline

Corrective RAG ([Yan et al., 2024](https://arxiv.org/abs/2401.15884)), adapted so the fallback is the machine itself rather than web search:

1. **Knowledge base.** Every man page for 50 everyday tools: one chunk per option entry, the NAME/SYNOPSIS, and every other paragraph. Format specifiers (stat's `%z`), date arithmetic and EXAMPLES live outside the option list.
2. **Retrieve.** BM25 and `bge-small-en-v1.5` embeddings, combined with reciprocal rank fusion.
3. **Grade.** The model marks which excerpts help with the task.
4. **Correct.** The model names the installed commands it plans to use, and the action follows from whether the relevant excerpts document them:
   - *correct:* they cover every planned command, so use them as is.
   - *ambiguous:* they cover some, so add retrieval from the missing commands' pages.
   - *incorrect:* nothing relevant, so retrieve from the planned pages only.
5. **Refine.** Keep the chosen excerpts, plus each command's synopsis (its complete flag list).
6. **Generate, verify, repair.**
   - The verifier parses the command with `shlex`, through pipes, `&&`, `$(…)`, `<(…)`, loops, `xargs` and `find -exec`.
   - It splits bundles (`-la`) and attached values (`-n5`, `-v-3d`), and skips each flag's argument.
   - It checks every flag against the parsed man page. Up to two repair rounds feed the violations and the relevant entries back to the model.

The man page parser relies only on the option layout BSD and GNU share, so on Linux it checks against GNU's pages instead.

## Results

`eval/tasks.json` holds 20 tasks with fixture files. Each command runs in a fresh copy of the fixtures under `sandbox-exec` (no network, no writes outside the folder). A task passes when the output matches the reference command's output. Most tasks are GNU traps; a few are controls. Design choices were made on the 6 **dev** tasks; the 14 **held-out** tasks were run once, after the design was frozen.

Model: `qwen2.5:3b` via Ollama, CPU only.

| | dev (6) | | held-out (14) | |
|---|---|---|---|---|
| mode | works | bad flags | works | bad flags |
| no retrieval | 17% | 33% | **36%** | 21% |
| plain RAG (top-8 chunks) | 17% | 17% | 7% | 29% |
| CRAG, before repair | 33% | 0% | 21% | 14% |
| **CRAG** | **33%** | **0%** | 29% | **7%** |

What this shows, honestly:
- **Invalid flags drop.** On held-out tasks CRAG cuts commands with an invalid flag or command from 21% to 7%, a third of the no-retrieval rate and a quarter of plain RAG's. The repair loop accounts for half of that drop.
- **Correctness doesn't improve at 3B.** CRAG does not make a 3B model *more correct* than no retrieval (29% vs 36%; 14 tasks, so that gap is one task). The remaining failures are semantic: `%s` instead of `%z`, `date -v` without `-j`, `head` printing file headers, `wc -l file` printing the name. Those need a better model, not better retrieval.
- **Plain RAG hurt the small model badly** (7%). It copied plausible-looking options from unrelated pages. Grading, planning and refining are what turn retrieval from noise into a signal.
- **The verifier is the dependable part.** It is deterministic and catches 10 of 10 GNU traps, with 0 false alarms on 38 valid BSD commands (see the tests). Reading the held-out outputs revealed two verifier bugs, fixed after the run: `sh -c` was wrongly flagged, and `date -1700000000` passed as an obsolete count. The table reports the verifier as it was when the eval ran.

Per-task commands and outcomes are in `eval/results-dev.json` and `eval/results-heldout.json`.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[test]'
ollama pull qwen2.5:3b              # or point FLAGCOP_LLM_URL at any OpenAI-compatible server
.venv/bin/flagcop check "date -d yesterday"
.venv/bin/flagcop "print pets.txt last line first"
.venv/bin/python -m pytest -q tests                       # 27 tests, no model needed
.venv/bin/python -m eval.run_eval dev heldout             # macOS only: uses sandbox-exec
```

| variable | default |
|---|---|
| `FLAGCOP_LLM_URL` | `http://localhost:11434/v1` |
| `FLAGCOP_MODEL` | `qwen2.5:3b` |

The first run embeds about 1,700 chunks and caches them in `.flagcop/`.

## Limits

- **Flags, not meaning.** It checks that flags exist, not what they do: `md5 -s notes.txt` passes verification and hashes the string "notes.txt".
- **Shell syntax isn't checked.** Bash-only syntax such as `<(…)` under `/bin/sh` is not flagged.
- **Some shells and builtins are skipped.** Their man pages describe options in prose, and `sh -c '…'` hides the real command in a string.
