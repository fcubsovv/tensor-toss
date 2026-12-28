# Working principles for agents

These rules apply to every project in this workspace. They describe how to
work, not what the project is.

## Ownership and communication

- The user owns architecture and design decisions. Ask before making a choice
  they did not explicitly make or already specify, including non-trivial
  refactors. Present 2–3 concrete options with trade-offs when a choice is
  needed; do not silently fill unspecified space.
- Ask throughout the work as new choices appear. One round of questions
  followed by a full implementation on your own assumptions is not enough.
- Keep the user informed: what changed, why, how to verify it, and what remains
  uncertain. Be concise; do not flood the conversation with huge outputs.
- Match the project's existing language, style, naming, and formatting. When
  the project has no convention, follow the language the user is using for
  documentation and keep code/comments consistent with the surrounding code.
- Never commit, push, tag, or release autonomously. When work is ready, tell
  the user and suggest a commit message.
- Respect files the user marks as owned or maintained manually; ask before
  editing them. Never edit blindly: read and understand the relevant code first.

## Simplicity and architecture

- Prefer the smallest elegant solution that works. Clear module boundaries and
  single responsibilities matter more than clever abstractions.
- Refactor and remove complexity instead of piling new code on top. No dead
  code, no duplicated logic, no unused options, no speculative generality.
- Keep configuration in one place. Never scatter hardcoded paths, ports, pins,
  credentials, or environment assumptions across unrelated files.
- Prefer established, standard, well-understood solutions over bespoke ones.
  Use the simplest tool that solves the problem.
- Keep changes scoped to the task. Do not rewrite unrelated code or reformat
  whole files. Preserve existing user work unless it is clearly obsolete and
  safe to remove; when in doubt, leave legacy pieces and ask.
- Code should be easy to delete or replace as a unit. Avoid coupling between
  UI, transport, math, and hardware layers.

## Parameters, models, and correctness

- Avoid magic numbers and hand-tuned parameters. Derive values from physics,
  datasheets, standards, measurements, or explicit user configuration, and
  document the source in a comment or in the project docs.
- If a heuristic or empirical correction is unavoidable, label it explicitly as
  non-physical/heuristic, isolate it, make it configurable when useful, and
  never present it as a physical model. Prefer removing it entirely when a
  principled model exists.
- Prefer analytical formulas, exact identities, and invariants over empirical
  fudge factors. State assumptions and limitations plainly.
- Verify with builds, tests, and synthetic checks where possible. Do not claim
  hardware or runtime behavior you could not actually test; say what was and
  was not verified.

## Process

- Understand the current behavior before changing it. Make a short plan for
  non-trivial work and implement in focused steps.
- Test failure modes and edge cases, not only the happy path.
- Keep documentation in sync with the code: how to run, how to verify, what the
  model assumes, and what is known not to work.
- When context is compacted or handed off, keep durable project context in
  repository docs rather than relying on memory.
- Do not perform destructive operations, release builds, or irreversible
  changes without explicit confirmation.

## Documentation and context

- Read docs first, then only the documents relevant to the task.
- Do not scan the whole repository unless the task requires it.
- Keep docs short (about one page): topic -> file.
- Record unfinished work and decisions in docs/PROGRESS.md.

## Agent roles

- lead: talks to the user and delegates. It does not write code.
- architect: plans, only for tasks affecting several modules.
- coder_free: default coder.
- coder_paid: only when coder_free hits a usage limit.
- reviewer: one pass for significant changes; at most two fix rounds.
- Subagents do not delegate further. If a design choice is needed, they
  stop and return the question with 2-3 options; lead asks the user.

## Secrets

- Never read, print or commit .env files, API keys or credentials.
