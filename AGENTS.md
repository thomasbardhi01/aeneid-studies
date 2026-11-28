# AGENTS.md: lab rules for every agent in this repo

These rules apply to Claude, Codex, Grok, OpenCode and any other agent working here.

## Boundaries
- **This repo is public.** Do not write in private hostnames, IPs, home paths, emails, key names, private repo names or client names. `scripts/check_export.py` blocks the common forms. It is a backstop, not a licence.
- **Never read, import or copy from the Vigil codebase, its data root or its lab folders.** If a task seems to need them, stop and ask the owner.
- **Never open credential files** (`.env*`, except `.env.example`; key files; config dirs holding tokens). Secrets come from the environment, set by the owner.
- **Sealed splits are off-limits.** An agent with write access to a study never reads that study's `sealed/` data. Sealed material is never committed here.

## Order before data
- A study's pre-registration lives in `studies/<id>/prereg/`. It is hashed (sha256) and timestamped before the data it governs is created or opened.
- An amendment is a new dated file that names the hash it amends. Never edit a frozen file.
- Analysis scripts are hashed before their first scored run, and the hash is recorded in `prereg/`.

## Honest numbers
- Every number in `results/` or `export/` comes from a run whose log is in `results/`. Never invent, interpolate or "illustrate" a value. If it isn't measured, it is `null`.
- Failed and aborted runs are logged and exported with their status. They are never deleted.
- Kill criteria fire as written. Report the outcome whatever it is.

## Money and machines
- State the hourly price and the cap before renting anything. The cap lives in the study's `configs/`.
- Terminate rented machines when the job ends. Record start, end and cost in `results/compute.jsonl`.

## Git
- Use small PRs on `study/<id>/*` branches. A human merges. Agents never merge, approve, or push to `main`.
