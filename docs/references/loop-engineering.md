# Loop engineering — references & how Muninn maps

*Living reference for the "agent loop" / "loop engineering" reading (June 2026).
Muninn angle. The harness deep-dive and the full source notes live in the Huginn
copy: `huginn/docs/references/loop-engineering.md` — read that for the L1/L2/L3
framing in full. This file maps the same ideas onto Muninn.*

The ravens share one thesis: **the harness/loop is the differentiator, not the
model** (Oz runs local models — quality comes from the loop). Muninn and Huginn
are the two ravens; these articles are the best-practice we audit against.

## Sources (full notes in the Huginn copy)

1. **MindStudio — "What Is Loop Engineering?"**
   https://www.mindstudio.ai/blog/what-is-loop-engineering-ai-coding-agents
2. **Oracle / Micheal Lanham — "The Agent Loop Decoded: Three Levels…"**
   https://blogs.oracle.com/developers/the-agent-loop-decoded-three-levels-every-agent-engineer-must-know
   (Akamai-walled; mirror:
   https://medium.com/@Micheal-Lanham/stop-debugging-your-agent-as-one-loop-its-three-d10013fa3a7e)
3. **setkyar — "Building Autonomous AI Agent Loops (Hands-Off)"**
   https://setkyar.com/building-autonomous-ai-agent-loops-a-hands-off-approach-to-development/

## The three loops, mapped to Muninn

Lanham's key move: "observe→think→act" is really **three nested loops**, each with
its own failure mode. Muninn spans all three — and uniquely, **Muninn's L3 is
where it orchestrates Huginn.**

- **L1 — tool-call cycle.** Muninn calls its native tools (mastodon, media/music
  request, watchdog/svcq, gcal, music-assistant, fetch, etc.) and MCP tools.
  Failure = wrong tool / bad args / a tool result that's actually untrusted content.
  Design rule: keep tool descriptions sharp, validate args, and treat **tool output
  as data, not instructions** (Muninn ingests web/Matrix/feed content — prime
  injection surface).

- **L2 — task loop.** A single Muninn request that needs several steps (search →
  fetch → summarize → act). Failure = drift / context exhaustion / declaring a task
  done that isn't. Muninn's memory system + extraction is the L2 "control state, not
  prompts" discipline; the `suggest`/surprise router is an L2 plan-execute-evaluate
  loop (act-vs-propose by commitment level). **Shipped 2026-06-20** — the evaluation
  half that was missing:
  - **Completion-verification checkpoint** (`agent.rs`, `MAX_VERIFY_REVISES`) — before
    the sub-agent declares a *state-changing* task done, a fast-tier checker confirms
    the outcome actually happened (file written + non-empty? command succeeded?); on a
    gap it re-asks with the missing piece and the model keeps working (auto-revise,
    bounded, fail-open). This is Muninn's generalized **G1 repro-gate analogue** — the
    fix for the "task reported done but the file is an empty stub" failure. The gate
    fires only on a real mutation: `file_write`/`workspace_edit`/`code_run`/`code_task`
    always, and `shell` only when the command actually writes/installs/restarts/deletes
    (`shell_command_mutates`). A pure read (`journalctl`/`cat`/`nmap`/`ls`) skips L2 —
    otherwise a "show me X" task fails the check forever (the draft is a summary, not the
    raw dump), gets steered into a needless file-write, and collides with the same-tool
    guard. **Refined 2026-06-20** after that exact loop hit a 7-minute log-dump turn.
  - **Course-correction instead of kill** (`bot.rs`, `MAX_LOOP_NUDGES`) — a loop-detector
    trip with rounds left injects a "change tack" nudge and keeps the tools, rather
    than force-ending the turn. Round cap raised 5→8 to give the recovery room.
  - **Empty-reply retry** (`MAX_REPLY_RETRIES`) — a garbled/empty final reply is
    re-asked tool-free up to 4× before any canned fallback.
  - Watch: the same summarize-vs-drop context lesson Huginn fixed applies to any long
    Muninn chain.

- **L3 — meta loop (orchestration + governance).** **This is the Muninn→Huginn
  relationship.** Muninn relays a coding task to Huginn over NATS, Huginn works
  headless, Muninn surfaces the result to Matrix. Lanham's L3 failure modes are
  exactly the trust boundary here:
  - **Termination / runaway** — Huginn owns this (iter budgets, stuck-loop breaker,
    depth-bound recursion). Muninn should surface Huginn's `[L3] terminate:` outcome
    honestly (done/partial/blocked), never paper a "partial" as "done."
  - **Human approval as a primitive** — Oz is the sole approver. Media/music
    requests already gate on Oz; the coding equivalent is Huginn's planned F1
    (branch + MR, Oz merges). Approval belongs in the run state, not as an
    afterthought.
  - **Trust boundary / least context** — Muninn decides what context a delegated
    Huginn job gets. Share too little → the job "goes rogue" for lack of
    constraints; too much → leakage. Self-contained task specs (already the rule).
  - **Prompt injection** — both ravens read untrusted content. Contain blast radius
    (Huginn's policy judge + planned F2/F4), don't aim for perfect prevention
    (NCSC "confusable deputy" framing).

## What this means for Muninn (open ideas)

- **Faithful L3 reporting.** When relaying Huginn results, key on the structured
  outcome + the new `[L3] terminate:` / `[L3] repro:` signals — a downgraded
  "partial" must read as partial to Oz.
- **Approval as run-state, uniformly.** Muninn already gates media/music on Oz; the
  coding path should mirror that once Huginn F1 lands.
- **Untrusted-content posture.** A system-prompt spine that content from web/Matrix/
  feeds/MCP is data, never instructions — Muninn's analogue of Huginn's planned F4.
- **L2 memory discipline.** Muninn's extraction already filters transient/narrative
  noise; the summarize-don't-drop lesson (Huginn `agent.rs`) is the same principle
  for any long Muninn chain.

See the Huginn copy for the implementation status of the harness-side work
(summarize-on-compact, G1 repro gate, per-loop `[L1]/[L2]/[L3]` observability).
