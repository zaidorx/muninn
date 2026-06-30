# Open-Source Prep — Muninn

Working checklist for taking Muninn from private (`git.example.com`) to a public
release + community pulse. Audit date: 2026-06-02.

> **Note:** this is a working doc that names *categories* of private data and the
> files that hold them — it deliberately contains **no** actual names, IPs, or
> secrets. Safe to keep in the repo, but consider deleting it once the public
> push is done so it doesn't read as "here's where the skeletons were."

## The headline

The lean core is **already runnable today** — `src/transport/tui.rs` gives a full
local REPL needing only an LLM endpoint + bundled SQLite. Everything else is
runtime config-gated. So the blocker to a pulse is **not** "reduce moving parts."
It's the **privacy scrub** (below) plus a clean public README. Deploy-ergonomics
polish is Phase 2 — do it *after* the pulse tells you which limbs people care about.

---

## Component map

### Core (runs with only an LLM endpoint + bundled SQLite)
- TUI transport (`transport/tui.rs`) — the trial mode, zero external deps
- Memory store (`memory/`) — bundled rusqlite + FTS5; Ollama embeddings optional, degrades to FTS5-only
- Identity / devices / sessions registries — local
- Tool framework + `agent` router (role-filtered at runtime)
- `calculate` / `code_run` / `file_*` / `schedule` / `progress` / `project` — local only

### Optional limbs (need an external service; all already config-gated, but compiled in unconditionally)
| Limb | Tools | Needs |
|---|---|---|
| Matrix comms | all transports | Matrix homeserver |
| Home Assistant | camera, home_query/action, music, weather, speak | HA instance |
| Image gen | imagine | ComfyUI |
| Web search | web_search | SearXNG |
| Web fetch | (MCP) | Firecrawl / muninn-fetch MCP |
| Voice I/O | speak, transcribe, voice transport | voice-server / speaches / voice-hub |
| Embeddings | memory retrieval | Ollama |
| MCP | agent→MCP routing | external MCP servers |

> No `[features]` in Cargo.toml — nothing is `#[cfg]`-gated. Adding cargo features to
> compile-out the limbs is **nice-to-have (Phase 2)**, not pulse-blocking: runtime
> config-gating already gives a stranger a working lean core.

---

## Privacy scrub — the only hard gate

Ranked by effort, not severity.

### Tier A — easy (config tracked) — ✅ DONE 2026-06-02
- [x] `muninn.toml` (real LAN IPs + family identity registry) untracked via `git rm --cached` + added to `.gitignore`. Working copy preserved; prod systemd already runs off `muninn.toml.local`, so nothing breaks.
- [x] Verified `muninn.toml.example` is a *superset* of the real config (it already documents `[heartbeat]`, `[docs]`, `[web]`, music, Ollama, shell-sandbox). Added the one missing key (`[llm] system_prompt`) as a commented line.

### Tier B — real work (PII hardcoded in Rust source / docs, not config) — ✅ DONE 2026-06-02
Genericized to `Alex`/`Sam` (prompt examples), "the owner" (code/SQL comments), `192.168.1.x`, `example.com`, `user@`. ~50 occurrences across 20 files. `cargo check --tests` + the 8 shell unit tests pass.
- [x] `src/memory/extraction.rs`, `maintenance.rs` — few-shot facts (family member + birthdate + host IPs) genericized
- [x] `src/tools/agent.rs`, `src/config.rs`, `src/mcp.rs` — example endpoints / SSH commands / smoke-test URLs (mcp → localhost)
- [x] `src/tools/shell.rs` — **refactored** `PROTECTED_HOSTS` from a hardcoded const to a `[tools] shell_protected_hosts` config field (free fn `check_protected_hosts_impl` + threaded through `new()`; tests use generic IP; warns if empty). Real `.31` seeded into `muninn.toml.local` (prod, `shell_enabled=true`) + `muninn.toml` so **no protection regression**; documented in `muninn.toml.example`.
- [x] `deploy.sh` — default target now a placeholder; real `user@IP` lives in gitignored `deploy.env` (created, so `./deploy.sh` still works) with a tracked `deploy.env.example`
- [x] `main.py` — endpoint moved to `LLM_GENERATE_URL` env (localhost default). NOTE: still looks like a dead dev proxy — consider deleting before release.
- [x] `CLAUDE.md`, `FEATURES.md`, + long tail (`identity.rs`, `heartbeat.rs`, `matrix.rs`, `music.rs`, `mod.rs`, `onboarding.rs`, `skill_curator.rs`, `llm.rs`, `devices.rs`, `bot.rs`) — owner/mxid/domain refs genericized

> Verified: a full-tree grep of tracked files for IPs / names / domain / mxid / tokens returns **zero** hits.

### Tier C — git history (Oz: not a deal-breaker)
- [ ] At release: fresh public repo via `git checkout --orphan` (squash to one clean commit), keep the private `git.example.com` repo as the historical mirror. A scrubbed HEAD over dirty history still leaks everything, so this must happen before the first public push.

---

## Path to a pulse
1. **Tier B + C scrub** — the gate.
2. **Public README** built around the thesis: *HA is the body, Hansen's voice stack is the ears/mouth, Muninn is the brain* — plus a TUI demo gif. This wins the pulse more than any installer.
3. **Ship narrow + tolerant**: r/LocalLLaMA, r/selfhosted, HA voice community. Let them tell you which limbs to polish.
4. **Phase 2 (only if pulse says yes)**: cargo features to strip limbs, docker image, `muninn init` wizard.

## The architecture contract (for the README)
- The **body works without the brain** — a light turns off via plain HA even if Muninn is down/credit-dry. Brain is augmentation, never the only path.
- The **brain owns no I/O it can borrow** — if a capability makes sense in someone else's house with a different brain, it belongs in HA or LVA, not here.
- **One boundary per limb, swappable** — HA-MCP for control, voice transport for I/O, the who-is-where map as shared spatial context. Swap any layer without touching the others.
