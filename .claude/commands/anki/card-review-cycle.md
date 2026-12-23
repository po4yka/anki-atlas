---
description: "Autonomous card review cycle: scan, improve, delete, generate cards using autoresearch loop pattern"
argument-hint: "[--resume] [Deck: <name>] [Topic: <path>] [Loop-Kind: audit|generation|both] [Iterations: N] [Scanners: fsrs,duplicates,llm-review] [Apply: auto|dry-run]"
---

Read the skill protocol before you ask the user a question; the protocol defines which questions to ask.

## Argument Parsing (do this FIRST, before reading any files)

Extract these from $ARGUMENTS -- the user may provide extensive context alongside config. Ignore prose and extract ONLY structured fields:

- `--resume` -- resume from a previous checkpoint (skips interactive setup)
- `Deck:` -- Anki deck name filter (optional)
- `Topic:` -- Taxonomy path filter (optional)
- `Loop-Kind:` -- `audit` (default), `generation`, or `both`
- `Iterations:` or `--iterations` -- integer N for bounded mode (if set, run exactly N iterations, then stop)
- `Scanners:` -- comma-separated extras: `fsrs`, `duplicates`, `llm-review` (audit scanner always runs)
- `Apply:` -- `auto` (default) or `dry-run`

If `Iterations: N` or `--iterations N` is found, set `max_iterations = N`. Track `current_iteration` starting at 0. After iteration N, print final summary and STOP.

## Execution

1. Read the skill protocol: `.claude/skills/card-review-cycle/SKILL.md`
2. If `--resume` is set -- proceed directly to Phase 0 resume path (reads checkpoint)
3. If Deck, Loop-Kind, and Iterations are all extracted -- proceed directly to Phase 0
4. If any critical field is missing -- use `AskUserQuestion` with batched questions as defined in SKILL.md "Interactive Setup" section
5. Execute the autonomous loop: Scan -> Next -> Fix -> Resolve -> Verify -> Decide -> Log -> Repeat
6. If bounded: after each iteration, check `current_iteration < max_iterations`. If not, STOP and print summary.

Start the loop when the config is complete. Run it in the foreground, not in the background, so that the user sees the output live. Stop only when the user interrupts, the queue is empty, `max_iterations` is reached, or a usage limit is detected.
