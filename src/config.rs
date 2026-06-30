use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::PathBuf;

#[derive(Debug, Deserialize)]
pub struct Config {
    pub matrix: Option<MatrixConfig>,
    pub tui: Option<TuiConfig>,
    pub web: Option<WebConfig>,
    pub llm: Option<LlmConfig>,
    pub memory: Option<MemoryConfig>,
    pub tools: Option<ToolsConfig>,
    pub docs: Option<DocsConfig>,
    pub heartbeat: Option<HeartbeatConfig>,
    pub alertmanager: Option<AlertmanagerConfig>,
    /// Identity registry seed — `[[users]]` blocks. See identity.rs and
    /// project_wake_word_free_voice.md (M1a).
    #[serde(default)]
    pub users: Vec<crate::identity::UserConfig>,
    /// Device registry seed — `[[devices]]` blocks. See devices.rs and
    /// project_wake_word_free_voice.md (M1b).
    #[serde(default)]
    pub devices: Vec<crate::devices::DeviceConfig>,
    /// Voice transport — accepts ambient speech events from voice-hub
    /// over HTTP. See transport/voice.rs and project_wake_word_free_voice.md
    /// (M2). Omit the section to leave the transport disabled.
    pub voice: Option<VoiceConfig>,
    /// Audio companion — when an incoming Matrix message was an `m.audio`
    /// voice note, send a TTS audio reply alongside the text reply. Replies
    /// longer than `length_threshold` chars get a one-sentence summary via
    /// `summary_url` first. Omit to disable.
    pub audio_companion: Option<AudioCompanionConfig>,
    /// Persona override catalog — `[[persona_voices]]` blocks. When a voice
    /// transcript opens with one of an entry's `tokens` (after an optional
    /// greeting like "hey"/"hola"/"oye"), the reply is voiced with the
    /// entry's `voice` and the entry's `system_prompt` is injected as a
    /// per-turn addendum to Kai's base prompt. Persona sticks per-device
    /// for `[voice].persona_ttl_seconds` (default 60). See transport/persona.rs.
    #[serde(default)]
    pub persona_voices: Vec<crate::transport::persona::PersonaVoiceConfig>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct AudioCompanionConfig {
    /// Master switch. Default true when the section is present.
    pub enabled: Option<bool>,
    /// OpenAI-compatible TTS endpoint (e.g. Kokoro-FastAPI on Odin).
    /// POSTed at `{tts_url}/v1/audio/speech`. No default — required.
    pub tts_url: String,
    /// TTS model name (default: "kokoro").
    pub tts_model: Option<String>,
    /// Fallback voice when the sender has no `tts_voice` configured (default: "heart").
    pub default_voice: Option<String>,
    /// Character threshold above which the spoken reply gets summarized
    /// via `summary_url`. Default 240 (≈30 s of TTS).
    pub length_threshold: Option<usize>,
    /// OpenAI-compatible chat completions endpoint for the summarizer
    /// (e.g. odin-small). POSTed at `{summary_url}/v1/chat/completions`.
    /// When unset, long replies are TTS'd in full.
    pub summary_url: Option<String>,
    /// Model name passed to the summarizer (default: "odin-small").
    pub summary_model: Option<String>,
    /// Skip audio entirely when more than this fraction of the reply
    /// is inside fenced code blocks (default 0.5).
    pub skip_if_code_ratio: Option<f32>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct VoiceConfig {
    /// Bind address for the voice receiver (default: "127.0.0.1:7793").
    /// LAN-bind ("0.0.0.0:7793") to receive from voice-hub on .46.
    pub bind: Option<String>,
    /// Optional shared secret. When set, requests must include matching
    /// `X-Muninn-Voice-Secret` header. Empty/absent = no auth (LAN trust).
    pub shared_secret: Option<String>,
    /// Drop voice events whose pyannote `confidence` is below this. Default
    /// 0.0 (pass everything; let M4 gate handle classification).
    pub min_confidence: Option<f32>,
    /// Voice-server `/speak` URL for auto-TTS-routing replies back through
    /// the device's media_player. When None, send_message is log-only and
    /// the LLM must call the `speak` tool explicitly. Typically the same
    /// as `[tools] voice_server_url`.
    pub voice_server_url: Option<String>,
    /// Voice name passed through to `/speak` for transport-routed replies.
    /// Default "heart" (Kai's default voice). Per-user voice is layered on
    /// top by the speak tool.
    pub tts_voice: Option<String>,
    /// Persona session TTL in seconds. After this idle interval the
    /// per-device active persona expires and the user's default voice
    /// takes over again. Default 60. See [[persona_voices]] in root config.
    pub persona_ttl_seconds: Option<u64>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct WebConfig {
    /// Bind address for the web transport (default: "127.0.0.1:7792").
    /// Loopback-only by default; flip to "0.0.0.0:7792" once auth is hardened.
    pub bind: Option<String>,
    /// OIDC issuer base URL — used to fetch JWKS at
    /// {issuer}/.well-known/openid-configuration. Required.
    pub oidc_issuer: Option<String>,
    /// OIDC public client id the browser SPA authorizes as. Injected into
    /// chat.html at serve time. Required for the in-page login flow.
    pub oidc_client_id: Option<String>,
    /// OAuth scopes the SPA requests (space-separated). Default:
    /// "openid profile email roles".
    pub oidc_scope: Option<String>,
    /// Expected `aud` claim. If absent, audience is not enforced (matches
    /// OpenIddict's default which omits aud unless a resource is specified).
    pub oidc_audience: Option<String>,
    /// Allow-list of `sub` (subject) claim values. Empty/absent = any
    /// authenticated user accepted.
    pub allowed_subjects: Option<Vec<String>>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct TuiConfig {
    /// Display name for the user in the TUI (default: "You")
    pub user_name: Option<String>,
    /// Channel ID for memory scoping (default: "tui:local")
    pub channel_id: Option<String>,
    /// Path to the TUI database (default: "./data/muninn-tui.db")
    pub db_path: Option<String>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct DocsConfig {
    /// Port for the embedded docs web server (default: 7790)
    pub port: Option<u16>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct HeartbeatConfig {
    /// Enable the heartbeat worker (default: false)
    pub enabled: Option<bool>,
    /// Matrix room ID to send heartbeat reports to
    pub room_id: String,
    /// Base check interval in seconds (default: 900 = 15 min). The worker wakes at this
    /// interval and runs any tasks whose schedule has elapsed.
    pub interval_secs: Option<u64>,
    /// Transport to send messages on (default: "matrix")
    pub transport: Option<String>,
    /// Name to address the user as in alerts/reminders (e.g. "Alex"). When unset,
    /// messages are name-neutral.
    pub address_as: Option<String>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct AlertmanagerConfig {
    /// Enable the Alertmanager webhook receiver (default: false)
    pub enabled: Option<bool>,
    /// Port to bind the webhook server on (default: 7793). Binds 0.0.0.0 so the
    /// k8s cluster can POST to this host over the LAN.
    pub port: Option<u16>,
    /// Matrix room ID to post alerts to (e.g. the ops/heartbeat room)
    pub room_id: String,
    /// Bearer token required in the Authorization header (empty/omitted = no auth)
    pub bearer_token: Option<String>,
    /// Transport to post on (default: "matrix")
    pub transport: Option<String>,
    /// Auto-remediation actions, matched by firing alertname. When a firing
    /// alert's `alertname` matches one of these, the `command` (argv, no shell)
    /// is run — rate-limited by `cooldown_secs` — and its result is appended to
    /// the Matrix alert. Trusted config only (never the LLM). See
    /// project_infra_monitoring + the Onkyo auto-deauth (session-log 2026-06-22).
    #[serde(default)]
    pub remediation: Vec<RemediationConfig>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct RemediationConfig {
    /// Alertname that triggers this remediation (matched against firing alerts).
    pub alertname: String,
    /// Command to run as argv (no shell). e.g. ["ssh", "-i", "<key>", ...].
    pub command: Vec<String>,
    /// Minimum seconds between runs of this action (default: 300).
    pub cooldown_secs: Option<u64>,
    /// Human-readable description, shown in the Matrix remediation note.
    pub description: Option<String>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct ToolsConfig {
    /// SearXNG URL for web search (default: none — disables web search)
    pub searxng_url: Option<String>,
    /// Max search results to return (default: 5)
    pub search_max_results: Option<usize>,
    /// Enable the shell tool (default: false — opt-in only)
    pub shell_enabled: Option<bool>,
    /// Shell command timeout in seconds (default: 30)
    pub shell_timeout_secs: Option<u64>,
    /// Sandbox hosts: SSH commands targeting these IPs skip safety gates entirely.
    /// Example: ["192.168.1.29"]
    pub shell_sandbox_hosts: Option<Vec<String>>,
    /// Whitelist of remote hosts the shell tool may SSH/scp/rsync/etc to.
    /// Empty (or unset) = ALL outbound remote-exec is denied. Hosts here are
    /// allowed BUT still go through fast_reject + safety judge — defense in
    /// depth against the model crafting destructive commands aimed at allowed
    /// hosts. The destination-side `muninn-gate.sh` enforces a tighter
    /// per-host allowlist; this field gates the *attempt* at the source.
    /// Example: ["192.168.1.30", "192.168.1.40", "192.168.1.46", "192.168.1.25"]
    pub shell_ssh_remote_allowlist: Option<Vec<String>>,
    /// Hosts the shell tool may NEVER ssh/scp/rsync into, even via a hop through
    /// a sandbox host. Critical infrastructure (Home Assistant, routers).
    /// Empty (or unset) = nothing blocked. Example: ["192.168.1.31"]
    pub shell_protected_hosts: Option<Vec<String>>,
    /// Give the shell tool unrestricted `adb` access: a command that is a single
    /// `adb` invocation (first token is `adb`/`*/adb`, no UNQUOTED host-shell
    /// operators) bypasses fast_reject + the safety judge, exactly like a sandbox
    /// host. Operators *inside* an `adb shell '...'` quoted argument (destined for
    /// the device) are fine; a top-level `;`/`|`/`&`/`<`/`>`/`` ` ``/`$(` disqualifies
    /// the bypass so any chained host command still hits the gates. Default false.
    pub shell_adb_full_access: Option<bool>,
    /// Give the shell tool "full rein" over its own host: any command that runs
    /// LOCALLY (no outbound ssh/scp/rsync/etc. — see `contains_remote_exec`)
    /// skips the LLM safety judge and gets the longer sandbox timeout, so Muninn
    /// can self-administer (sudo, apt, systemctl, reboot, edit its own configs).
    /// A trimmed tripwire of irreversible-destruction patterns (rm -rf /, mkfs,
    /// dd→disk, wipefs, fork bomb) still fires so a hallucination can't brick the
    /// VM. Remote/infra protection is untouched: the protected-host gate and the
    /// outbound-ssh allowlist run BEFORE this bypass, so HA & other hosts stay
    /// gated. Default false.
    pub shell_local_full_access: Option<bool>,
    /// Enable the calculate tool (default: true)
    pub calculate_enabled: Option<bool>,
    /// Calculate timeout in seconds (default: 10)
    pub calculate_timeout_secs: Option<u64>,
    /// ComfyUI URL for image generation (e.g. "http://192.168.1.21:8188").
    /// This is the Flux 2 Klein instance (the `imagine` baseline).
    pub comfy_url: Option<String>,
    /// Optional second ComfyUI URL serving Ideogram 4 (e.g.
    /// "http://192.168.1.21:8189"). When set, the `imagine` tool can route
    /// `model = "ideogram"` requests here (text/typography/poster strength).
    /// Absent → only Flux is available.
    pub comfy_url_ideogram: Option<String>,
    /// Mastodon posting tool config (`[tools.mastodon]`). Absent/disabled → the
    /// `mastodon` tool is not registered.
    pub mastodon: Option<MastodonConfig>,
    /// Frigate NVR base URL (e.g. "http://media-host:5000"). Used only to
    /// seed the sub-agent's infrastructure map so it stops guessing the host
    /// when asked about camera/stream health (it reaches the API directly via
    /// the `shell` tool: `{frigate_url}/api/stats`). Defaults to
    /// `http://media-host:5000` when absent. Not consumed by the `camera`
    /// tool, which snapshots through HA's camera_proxy.
    pub frigate_url: Option<String>,
    /// Home Assistant URL (e.g. "http://192.168.1.31:8123")
    pub ha_url: Option<String>,
    /// Home Assistant long-lived access token
    pub ha_token: Option<String>,
    /// Matrix user IDs allowed to use HA tools (home, camera). If empty/absent, all users allowed.
    pub ha_allowed_users: Option<Vec<String>>,
    /// "Open house" mode (Oz 2026-06-23): when true, ANY speaker — recognized,
    /// guest, or unknown — may use the house-control tools (lights/locks/garage/
    /// thermostat, music, photos, presence, home_query/home_action, speak,
    /// media/music/subtitle requests). The goal is low-friction adoption +
    /// usage/clip data collection. The *family-private* surfaces stay gated even
    /// in open mode: `camera` (surveillance) and `memory_lookup` (personal data),
    /// plus all computer-admin tools (shell/email/calendar/contacts/code/identity/
    /// self_restart). Default false → strict role matrix. Flip to false + restart
    /// to revert fully. Enforced in `tools::agent::role_allows` via a process
    /// flag set at boot (`set_open_house`).
    pub open_house: Option<bool>,
    /// `presence` tool toggle (who/what is where + co-location). Needs ha_url/ha_token.
    pub presence_enabled: Option<bool>,
    /// A GPS fix older than this (seconds) is reported as "location unknown",
    /// never a current place, and never clustered. Default 1800 (30 min).
    pub presence_stale_secs: Option<i64>,
    /// Two fresh fixes within this many metres count as the same place
    /// (co-location). Default 150.
    pub presence_colocate_meters: Option<f64>,
    /// Canonical `user_id`s allowed to see live people on the map's
    /// `/map/people` endpoint (server-side hard gate). Empty/absent = nobody.
    /// The auth `map_family` role gates the front-end; this is the real gate.
    pub presence_map_allowed_users: Option<Vec<String>>,
    /// Music Assistant config entry id (from HA). Needed by the `music` tool's
    /// search / get_library calls. If absent, the music tool still does
    /// transport/volume/play-by-name, but "play some music" (favorites + random
    /// fill) and library search are disabled. Obtain via HA WS
    /// `config_entries/get` (domain "music_assistant") or Dev Tools.
    pub music_assistant_config_entry_id: Option<String>,
    /// Default `media_player.*` entity (or speak-style alias) the `music` tool
    /// targets when no player is named and the originating room has no
    /// audio_out device. Optional.
    pub music_default_player: Option<String>,
    /// Room/location word → `media_player.*` entity, for the `music` tool.
    /// `[tools.music_rooms]` table, e.g. `bar = "media_player.pixel_3xl"`.
    /// Checked (separator-insensitively) before friendly-name matching, so
    /// "play on the bar" reliably hits the mapped player. HA areas are not
    /// used because MA-wrapped players inherit them inconsistently.
    pub music_rooms: Option<std::collections::HashMap<String, String>>,
    /// Place/room word → HA object-id prefix of an esphome-android display, for
    /// the `photos` tool. `[tools.photo_displays]` table, e.g.
    /// `"master bedroom" = "master_bedroom_t90"` → presses
    /// `button.master_bedroom_t90_{show,hide}_photos`. Separator-insensitive
    /// match; consulted with the voice `ctx.room` default.
    pub photo_displays: Option<std::collections::HashMap<String, String>>,
    /// Camera name → go2rtc stream src, for the `show_camera` tool.
    /// `[tools.cameras]` table, e.g. `driveway = "driveway"`, `garage = "garage_ptz"`.
    pub cameras: Option<std::collections::HashMap<String, String>>,
    /// Place/room word → esphome-android display object-id prefix, for the
    /// `show_camera` tool. `[tools.camera_displays]` table, e.g.
    /// `"living room" = "android_google_tv_streamer"` → sets
    /// `text.android_google_tv_streamer_camera_stream`.
    pub camera_displays: Option<std::collections::HashMap<String, String>>,
    /// go2rtc host:port serving HLS for `show_camera` (default media-host:1984).
    pub go2rtc_url: Option<String>,
    /// Jellyseerr media-request integration (`[tools.jellyseerr]`). Powers the
    /// `media_request` tool (search + request via Jellyseerr → Radarr/Sonarr),
    /// the in-memory availability-notify poller, and the child-approval queue.
    /// Absent or `enabled = false` → the tool isn't registered and the poller
    /// isn't started (same opt-in pattern as `[tools.email]`).
    pub jellyseerr: Option<JellyseerrConfig>,
    /// Bazarr subtitle integration (`[tools.bazarr]`). Powers the `subtitles`
    /// tool (on-demand subtitle search + download + auto-sync via Bazarr).
    /// Absent or `enabled = false` → the tool isn't registered.
    pub bazarr: Option<BazarrConfig>,
    /// Jellyfin integration (`[tools.jellyfin]`) — lets the `subtitles` tool
    /// trigger a library scan after a download so the new sub shows up. Optional.
    pub jellyfin: Option<JellyfinConfig>,
    /// Lidarr music-request integration (`[tools.lidarr]`). Powers the
    /// `music_request` tool (album/artist search + request straight to Lidarr —
    /// the music *arr has no Jellyseerr-style portal), the completion-notify
    /// poller, and the owner-approval queue. Absent or `enabled = false` → the
    /// tool isn't registered and the poller isn't started.
    pub lidarr: Option<LidarrConfig>,
    /// Self-hosted maps API base URL (Nominatim + Valhalla behind the Caddy
    /// origin on .46). Powers the `geocode` + `route` tools. Defaults to
    /// `http://media-host:8090` when unset; both tools are always registered.
    pub maps_url: Option<String>,
    /// Kai voice server URL (e.g. "http://192.168.1.10:7799"). Enables the speak tool.
    pub voice_server_url: Option<String>,
    /// STT endpoint URL (e.g. "http://192.168.1.31:8123/api/stt/stt.onnx_asr").
    /// Enables the transcribe tool. Currently implements the Home Assistant STT REST API
    /// (WAV body + X-Speech-Content header). Audio is converted to 16 kHz mono PCM WAV
    /// via ffmpeg before upload.
    pub stt_url: Option<String>,
    /// Bearer token for the STT endpoint (e.g. HA long-lived access token).
    /// If not set, `ha_token` is used as a fallback when `stt_url` points at an HA host.
    pub stt_token: Option<String>,
    /// Default BCP-47 language for transcription (default: "en").
    pub stt_language: Option<String>,
    /// STT model id. When SET, the transcribe tool uses the OpenAI-compatible
    /// `/v1/audio/transcriptions` multipart API (point `stt_url` straight at a
    /// speaches/whisper server, e.g. "http://odin:8000/v1/audio/transcriptions",
    /// model "istupakov/parakeet-tdt-0.6b-v3-onnx") — direct to the engine, no
    /// Home Assistant in the loop. When UNSET, falls back to the HA STT REST API.
    pub stt_model: Option<String>,
    /// MCP servers to connect to
    pub mcp_servers: Option<Vec<McpServerConfig>>,
    /// Sandbox directory for development tools (default: "/tmp/muninn/sandbox")
    pub sandbox_path: Option<String>,
    /// Native TTS router (`[tools.tts]`). When present, the `speak` tool and the
    /// voice transport speak directly through HA `tts.speak` instead of POSTing
    /// to the standalone voice-server (`voice_server_url`). All fields optional;
    /// engine/voice maps fall back to ported defaults. Speaker room words come
    /// from `[tools.music_rooms]`. See `handout_voice_server_decommission`.
    pub tts: Option<TtsConfig>,
    /// Radio-host ("DJ") mode (`[tools.dj]`). When enabled, the `music` tool
    /// gains a `dj` action that turns a player into a radio station: a worker
    /// watches for song changes and speaks a short, language-matched, ducked
    /// on-air intro a few seconds into each track. Absent/`enabled = false` →
    /// the `dj` action is inert and the worker isn't started.
    pub dj: Option<DjConfig>,
    /// Email tool (`[tools.email]`). Master on/off toggle plus one or more
    /// `[[tools.email.accounts]]` blocks (IMAP read/search + SMTP send over
    /// the example.com Mailcow gateway by default). Absent or `enabled = false`
    /// → the `email` tool is never registered. Admin-only at the role gate.
    pub email: Option<EmailConfig>,
    /// Calendar tool (`[tools.calendar]`). Master toggle + one or more
    /// `[[tools.calendar.accounts]]` blocks (SOGo CalDAV on the example.com
    /// gateway by default). Events are stored locally (source of truth) and
    /// best-effort mirrored to CalDAV; reminders fire through the calendar
    /// reminder worker. Absent/`enabled = false` → tool not registered. Admin-only.
    pub calendar: Option<CalendarConfig>,
    /// Contacts tool (`[tools.contacts]`). CardDAV name→email/phone lookup over
    /// the SOGo Personal Address Book (same example.com mailbox). Absent or
    /// `enabled = false` → the `contacts` tool is never registered. Admin-only.
    pub contacts: Option<ContactsConfig>,
    /// YouTube tool (`[tools.youtube]`). Transcript→summary via the `yt-dlp`
    /// binary on the host. Absent/`enabled = false` → tool not registered.
    pub youtube: Option<YoutubeConfig>,
    /// Deep research tool (`[tools.research]`). Plan→search→fetch→synthesize a
    /// cited brief, over the configured SearXNG. Absent/`enabled = false` → not
    /// registered. Slow — meant to be backgrounded (`!bg`).
    pub research: Option<ResearchConfig>,
    /// Huginn code-delegation tool (`[tools.huginn]`). Publishes a coding task
    /// onto the NATS work-queue for the Huginn worker to do (build a feature,
    /// fix a bug in one of Oz's repos) and posts the result back to the room
    /// when it finishes. Admin-only. Absent/`enabled = false` → not registered.
    pub huginn: Option<HuginnConfig>,
}

/// `[tools.huginn]` — delegate coding tasks to the Huginn agent over NATS.
/// Muninn only speaks NATS here; the Huginn worker (on the box with the repos)
/// pulls the job, works it, and publishes the result back. Admin-only.
#[derive(Debug, Deserialize, Clone)]
pub struct HuginnConfig {
    pub enabled: Option<bool>,
    /// NATS server URL. Absent → the LAN JetStream NodePort default.
    pub nats_url: Option<String>,
    /// Work-queue subject Huginn workers consume. Absent → "huginn.tasks".
    pub subject: Option<String>,
    /// Optional shared secret matching the worker's `token`. Absent in the TOML
    /// → read from the `HUGINN_WORKER_TOKEN` env var (`.env`), keeping it out of
    /// the hand-synced config. Absent everywhere → no token sent (open LAN).
    pub token: Option<String>,
}

/// `[tools.youtube]` — YouTube transcript summarizer. Shells out to `yt-dlp`.
#[derive(Debug, Deserialize, Clone, Default)]
pub struct YoutubeConfig {
    /// Master toggle. `false`/absent → tool not registered.
    pub enabled: Option<bool>,
    /// Path to the `yt-dlp` binary (default: `yt-dlp` resolved via PATH).
    pub binary: Option<String>,
    /// Preferred caption language (default `en`).
    pub default_lang: Option<String>,
}

/// `[tools.research]` — deep research (plan→search→fetch→synthesize). Reuses the
/// top-level `[tools] searxng_url`. Registered only when `enabled = true`.
#[derive(Debug, Deserialize, Clone, Default)]
pub struct ResearchConfig {
    /// Master toggle. `false`/absent → tool not registered.
    pub enabled: Option<bool>,
    /// Max sub-questions the planner expands the topic into (default 3, max 6).
    pub max_subquestions: Option<usize>,
    /// Results fetched per sub-question search (default 4, max 10).
    pub results_per_search: Option<usize>,
    /// Per-page text budget fed to synthesis (default 4000 chars). With
    /// compression on, this is the *relevant* slice kept, not the first N chars.
    pub max_page_chars: Option<usize>,
    /// Fetch + read result pages (default true); false = synthesize from search
    /// snippets only (faster, shallower).
    pub fetch_pages: Option<bool>,
    /// Embeddings-based context compression (default true): chunk each page,
    /// embed via `[memory] ollama_url`, keep the chunks most relevant to the
    /// query within `max_page_chars`. No `ollama_url` → falls back to truncation.
    pub compress: Option<bool>,
    /// Cosine-similarity floor a chunk must clear to be kept (default 0.35).
    pub similarity_threshold: Option<f32>,
    /// Run one preliminary search before decomposing so the planner's
    /// sub-questions are grounded in what's actually findable (default true).
    pub ground_planner: Option<bool>,
    /// Iterative-deepening follow-up rounds (default 1, max 2): after the first
    /// gather, the LLM reflects on coverage gaps and runs targeted follow-up
    /// searches. 0 = single pass. Deepening raises the source ceiling 10→14.
    pub deepen_rounds: Option<usize>,
    /// Completion-token cap for the synthesis pass (default 6000, clamped
    /// 1024..16000). Overrides `[llm] max_tokens` so an in-depth report isn't
    /// clipped — raise it for longer reports if your model's context allows.
    pub synthesis_max_tokens: Option<u32>,
}

/// `[tools.contacts]` — CardDAV address book. One collection is plenty for
/// personal use; credentials live in muninn.toml.local.
#[derive(Debug, Deserialize, Clone, Default)]
pub struct ContactsConfig {
    /// Master toggle. `false`/absent → tool not registered.
    pub enabled: Option<bool>,
    /// CardDAV collection URL, e.g.
    /// `https://mail.example.com/SOGo/dav/<user>/Contacts/personal/`.
    pub carddav_url: Option<String>,
    /// Basic-auth username (full address for Mailcow/SOGo).
    pub user: Option<String>,
    /// Basic-auth password (muninn.toml.local only).
    pub password: Option<String>,
}

/// `[tools.calendar]` — calendar integration master config. The `calendar` tool
/// and its reminder worker are wired only when `enabled = true` (default false).
#[derive(Debug, Deserialize, Clone, Default)]
pub struct CalendarConfig {
    /// Master toggle. `false`/absent → tool + worker not started.
    pub enabled: Option<bool>,
    /// Default reminder lead times applied to a new appointment when the user
    /// doesn't specify (e.g. ["1 day", "1 hour"]). Each is "<N> <unit>" where
    /// unit ∈ minute/hour/day/week. A lead that lands in the past is skipped.
    pub default_reminders: Option<Vec<String>>,
    /// One block per calendar (CalDAV collection).
    #[serde(default)]
    pub accounts: Vec<CalendarAccountConfig>,
}

/// One `[[tools.calendar.accounts]]` block — a CalDAV calendar collection.
/// Credentials live in muninn.toml.local. SOGo default collection URL looks like
/// `https://mail.example.com/SOGo/dav/<user>/Calendar/personal/`.
#[derive(Debug, Deserialize, Clone)]
pub struct CalendarAccountConfig {
    /// Stable selector the LLM/user names to target this calendar (e.g. "muninn").
    pub id: String,
    /// Human label shown in listings (defaults to `id`).
    pub name: Option<String>,
    /// Per-account toggle (default true).
    pub enabled: Option<bool>,
    /// Used when a call omits `account`; first enabled wins if none is default.
    pub default: Option<bool>,
    /// CalDAV collection URL (the calendar to PUT/DELETE .ics files in).
    pub caldav_url: String,
    /// Basic-auth username (full address for Mailcow/SOGo).
    pub user: String,
    /// Basic-auth password (muninn.toml.local only).
    pub password: String,
}

/// `[tools.mastodon]` — Mastodon posting tool config. The `mastodon` tool is
/// registered only when `enabled = true`. `access_token` lives in
/// muninn.toml.local (write-scoped). Admin-only at the role gate.
#[derive(Debug, Deserialize, Clone, Default)]
pub struct MastodonConfig {
    /// Master toggle. `false`/absent → tool not registered.
    pub enabled: Option<bool>,
    /// Instance base URL, e.g. "https://social.example.com".
    pub instance_url: String,
    /// OAuth access token with write scope (and read for the `recent` action).
    pub access_token: String,
}

/// `[tools.email]` — email integration master config. The `email` tool is
/// registered only when `enabled = true` (default false — opt-in like shell).
/// Holds N accounts so "more than one mailbox" is just more `[[...accounts]]`.
#[derive(Debug, Deserialize, Clone, Default)]
pub struct EmailConfig {
    /// Master toggle. `false`/absent → tool not registered at all.
    pub enabled: Option<bool>,
    /// One block per mailbox. The tool picks the `default = true` account (or
    /// the first enabled one) when a call doesn't name an `account`.
    #[serde(default)]
    pub accounts: Vec<EmailAccountConfig>,
}

/// One `[[tools.email.accounts]]` block. Credentials live in muninn.toml.local
/// (gitignored) like every other secret. Sensible Mailcow/coabai defaults so a
/// minimal block is just id + user + password + hosts.
#[derive(Debug, Deserialize, Clone)]
pub struct EmailAccountConfig {
    /// Stable selector the LLM/user names to target this account (e.g. "muninn").
    pub id: String,
    /// Human label shown in `accounts` output (defaults to `id`).
    pub name: Option<String>,
    /// Per-account toggle (default true). Lets you keep a block but disable it.
    pub enabled: Option<bool>,
    /// Marks the account used when a call omits `account`. First enabled account
    /// wins if none is marked default.
    pub default: Option<bool>,
    /// IMAP host (e.g. "mail.example.com").
    pub imap_host: String,
    /// IMAP port (default 993).
    pub imap_port: Option<u16>,
    /// IMAP transport: "ssl" (implicit TLS, default), "starttls", or "none".
    pub imap_security: Option<String>,
    /// SMTP host (defaults to `imap_host`).
    pub smtp_host: Option<String>,
    /// SMTP port (default 587).
    pub smtp_port: Option<u16>,
    /// SMTP transport: "starttls" (default), "ssl" (implicit TLS), or "none".
    pub smtp_security: Option<String>,
    /// Login username for BOTH IMAP and SMTP (Mailcow uses the full address).
    pub user: String,
    /// Login password (muninn.toml.local only).
    pub password: String,
    /// From address on sent mail (defaults to `user`).
    pub from_address: Option<String>,
    /// Display name on the From header (defaults to `name` then `id`).
    pub from_name: Option<String>,
    /// Folder `archive` moves mail into (default "Archive").
    pub archive_folder: Option<String>,
    /// Folder `delete` moves mail into when not permanent (default "Trash").
    pub trash_folder: Option<String>,
}

/// `[tools.tts]` — native TTS router config. All fields optional.
#[derive(Debug, Deserialize, Clone, Default)]
pub struct TtsConfig {
    /// HA Kokoro TTS engine entity (default: "tts.openai_tts_kororo").
    pub kokoro_entity: Option<String>,
    /// HA OmniVoice TTS engine entity (default: "tts.openai_tts_kai_heart").
    pub omnivoice_entity: Option<String>,
    /// Default voice when a call doesn't name one (e.g. "heart"). Optional.
    pub default_voice: Option<String>,
    /// Voices served by the OmniVoice entity. If set, REPLACES the baked-in
    /// default set (clones + design descriptors). Track the OmniVoice container.
    pub omnivoice_voices: Option<Vec<String>>,
    /// Extra/override short-name → Kokoro-voice-id shortcuts. Merged over defaults.
    pub voice_shortcuts: Option<std::collections::HashMap<String, String>>,
    /// Extra/override speaker aliases (`alias → media_player.*` or `notify.*`).
    /// Merged over the baked-in legacy aliases; `[tools.music_rooms]` still wins
    /// for room words.
    pub speakers: Option<std::collections::HashMap<String, String>>,
    /// Speak to `media_player.*` targets as a Music Assistant **announcement**
    /// (`media_player.play_media` with `announce: true`) instead of plain
    /// `tts.speak`. MA then ducks any playing music and resumes it when the
    /// announcement ends — the un-duck timing MA handles for us. Default `true`;
    /// set `false` to revert to the interrupt-style `tts.speak`. `notify.*`
    /// phone targets are unaffected either way.
    pub duck_music: Option<bool>,
    /// Maps a resolved music/media_player entity → the LVA ESPHome
    /// `media_player.*` entity to announce on so the music **ducks** (LVA lowers
    /// its Sendspin stream −14 dB and plays the TTS on top via mpv) instead of
    /// **muting** (which is what announcing on the Music-Assistant/Sendspin
    /// entity does — it mutes the whole, possibly grouped, stream and the queue
    /// clock keeps running, so the song jumps forward). Include Sendspin→ESPHome
    /// pairs for room words AND ESPHome entities self-mapped (voice replies
    /// resolve straight to those). An entity absent from this map is treated as
    /// not-duck-capable (Cast/Nest) and falls back to `tts.speak`. Merged over
    /// the baked-in LVA-fleet defaults.
    pub announce_targets: Option<std::collections::HashMap<String, String>>,
}

/// `[tools.dj]` — radio-host mode. All fields optional.
#[derive(Debug, Deserialize, Clone, Default)]
pub struct DjConfig {
    /// Master toggle. Absent/`false` → the `music` `dj` action is inert and the
    /// worker isn't spawned.
    pub enabled: Option<bool>,
    /// Path to the personas+vibes markdown (default `dj.md`, relative to the
    /// working dir). Re-read per announcement so edits take effect live; missing
    /// or unparseable → baked-in defaults.
    pub md_file: Option<String>,
    /// How often to poll each active player for a song change (default 3s).
    pub poll_secs: Option<u64>,
    /// Seconds into a new track to deliver the intro (default 5.0). The intro is
    /// skipped if the song was changed/stopped before this point.
    pub announce_after_secs: Option<f64>,
    /// Auto-expire a DJ session after this many seconds of continuous non-playback
    /// (default 1800 = 30 min), so a "be a DJ" the user forgot about stops polling
    /// HA forever. Re-arms on the next "be a DJ". `0` disables auto-expiry.
    pub idle_timeout_secs: Option<u64>,
    /// Ground each intro in a quick `[tools] searxng_url` web search so patter
    /// cites real artist/song details instead of hallucinating from training data
    /// (default `true`). Inert if no `searxng_url` is configured. Set `false` to
    /// go back to model-only intros.
    pub web_grounding: Option<bool>,
}

/// Transport kind for an MCP server. Defaults to `stdio` so existing
/// `[[tools.mcp_servers]]` blocks keep working unchanged.
#[derive(Debug, Deserialize, Clone, Default, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum McpServerKind {
    #[default]
    Stdio,
    Http,
}

#[derive(Debug, Deserialize, Clone)]
pub struct McpServerConfig {
    /// Display name for this MCP server.
    pub name: String,
    /// Transport kind. Defaults to `stdio`.
    #[serde(default)]
    pub kind: McpServerKind,
    /// stdio: command to run (e.g. "python3", "npx", "node"). Required for stdio.
    #[serde(default)]
    pub command: String,
    /// stdio: command arguments.
    #[serde(default)]
    pub args: Vec<String>,
    /// stdio: extra environment variables.
    #[serde(default)]
    pub env: std::collections::HashMap<String, String>,
    /// http: endpoint URL (e.g. "http://192.168.1.29:7780/rpc"). Required for http.
    #[serde(default)]
    pub url: String,
    /// http: extra request headers (e.g. `X-Docs-Client = "muninn"`).
    #[serde(default)]
    pub headers: std::collections::HashMap<String, String>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct MatrixConfig {
    pub homeserver: String,
    pub user_id: String,
    pub password: String,
    pub store_path: Option<PathBuf>,
    /// Sync timeout in seconds (default: 10)
    pub sync_timeout: Option<u64>,
    /// Users allowed to interact (if empty, respond to everyone)
    pub allowed_users: Option<Vec<String>>,
    /// Days a non-current login session may sit idle before the boot-time
    /// device prune deletes it. Keeps actively-used sessions alive — notably
    /// the cron-scripts token that shares this Matrix account — while still
    /// clearing genuinely-dead leftovers from past restarts. Default: 30.
    pub prune_keep_active_days: Option<u64>,
}

/// One extra endpoint in the main model's round-robin pool (see
/// [`LlmConfig::api_peers`]). The same model on a different host; only the
/// fields that differ from the main `[llm]` block need to be set.
#[derive(Debug, Deserialize, Clone, Default)]
pub struct LlmEndpoint {
    pub url: String,
    /// Served-model-name at this host (e.g. "qwen-ar" on .78). Falls back to the
    /// main `model` when unset.
    pub model: Option<String>,
    /// Bearer token for this host; falls back to the main `api_key` when unset.
    pub api_key: Option<String>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct LlmConfig {
    pub api_url: String,
    pub model: Option<String>,
    /// Extra interchangeable endpoints to round-robin alongside `api_url` — the
    /// SAME model served on more than one host (e.g. Qwen on Odin .40 AND .78),
    /// so conversation/tool/extraction load spreads ~evenly across both. A dead
    /// peer is skipped to the next. Empty (default) = single-endpoint behavior.
    /// Each peer inherits `model`/`api_key` unless it overrides them. Applies
    /// ONLY to the main brain — the classifier/fast/fallback clients are
    /// different models/hosts and never inherit these peers.
    #[serde(default)]
    pub api_peers: Vec<LlmEndpoint>,
    /// Optional bearer token sent as `Authorization: Bearer <key>` on requests
    /// to `api_url`. Required for hosted OpenAI-compatible APIs (DeepSeek,
    /// OpenAI, etc.); leave unset for unauthenticated local servers (llama.cpp
    /// /vLLM on the LAN). Secret — keep it in muninn.toml.local only.
    pub api_key: Option<String>,
    /// Optional secondary endpoint for the topic classifier (and any other
    /// short, latency-sensitive prompts). Defaults to `api_url` when unset —
    /// in that case the classifier shares the main model. Point at odin-small
    /// (Qwen 3.5 4B on :30124) to keep classifier latency well under the 5s
    /// timeout that the big 27B model trips on every turn.
    pub classifier_url: Option<String>,
    /// Model id served at `classifier_url`. Defaults to `model` when unset.
    pub classifier_model: Option<String>,
    /// Bearer token for `classifier_url`. NOT inherited from `api_key` — when
    /// the main model is a keyed cloud endpoint but the classifier stays on a
    /// local server, this is left unset so the cloud key never leaks to it.
    pub classifier_api_key: Option<String>,
    /// Optional FAST-tier endpoint for the main conversational turn + sub-agent
    /// dispatch (model routing). When set, point this at odin-small (Gemma 4
    /// 26B-A4B MoE on :30124) — the fast, multimodal, perfect-tool-calling tier.
    /// `api_url` then becomes the QUALITY tier (Qwen3.6-27B on :30123) used only
    /// for escalated turns (code/research/analysis or an explicit `!deep`).
    /// Unset → no routing; every turn stays on `api_url` (back-compat).
    pub fast_url: Option<String>,
    /// Model id served at `fast_url`. Defaults to `model` when unset.
    pub fast_model: Option<String>,
    /// Bearer token for `fast_url`. NOT inherited from `api_key` (same rationale
    /// as `classifier_api_key`). Usually unset for a local odin-small server.
    pub fast_api_key: Option<String>,
    /// Optional FALLBACK brain on a SEPARATE host (resilience, not routing). When
    /// the main non-streaming path can't reach `api_url` (transport error or 5xx),
    /// it retries once here — e.g. point at .78 `qwen-ar` so a crashed Odin doesn't
    /// leave Muninn brain-dead. Unset → no failover (back-compat).
    pub fallback_url: Option<String>,
    /// Model id served at `fallback_url` (e.g. "qwen-ar"). Defaults to `model` when unset.
    pub fallback_model: Option<String>,
    /// Bearer token for `fallback_url`. NOT inherited from `api_key`.
    pub fallback_api_key: Option<String>,
    /// Extra fallback endpoints, round-robined together with `fallback_url` — the
    /// SAME local model on more than one host (e.g. Qwen on Odin .40 AND .78), so
    /// a sustained primary (DeepSeek) outage spreads failover across both boxes
    /// instead of hammering one. Empty (default) = single fallback. Each inherits
    /// `model` unless it overrides; keys are per-endpoint (never the main key).
    #[serde(default)]
    pub fallback_peers: Vec<LlmEndpoint>,
    /// Inline system prompt (legacy). Overridden by workspace files if workspace_path is set.
    pub system_prompt: Option<String>,
    /// Path to workspace directory containing personality markdown files (IDENTITY.md, RULES.md, etc.)
    /// Defaults to ~/.config/muninn/workspace/
    pub workspace_path: Option<String>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<u32>,
    pub presence_penalty: Option<f64>,
    /// Per-request reasoning budget for conversation calls (llama.cpp only).
    /// Internal calls (safety judge, extraction) always use 0 (no thinking).
    pub reasoning_budget: Option<i32>,
    /// Enable thinking mode for conversation calls (vLLM/Qwen only).
    /// Uses chat_template_kwargs: {"enable_thinking": true/false}.
    pub enable_thinking: Option<bool>,
    /// Include full tool-call arguments and tool-result content in data/logs/ context dumps.
    /// Default false (privacy-first) — tool results can carry SSH targets, file contents,
    /// credentials, and internal network topology. Set true only for active debugging.
    pub log_tool_results: Option<bool>,
    /// Capture every conversation LLM exchange as a replayable JSONL record under
    /// data/logs/replay/, one file per conversation session (delimited by !clear),
    /// keeping the last 5 sessions per channel. Records carry the EXACT request
    /// (fully-built system prompt, messages, tool defs, sampling params) plus the
    /// response — so a record can be POSTed straight back to /v1/chat/completions
    /// to A/B-test prompt changes (see `muninn replay`). Default true.
    /// Unlike the human-readable .log, these are unredacted by necessity (replay
    /// needs the real tool results); data/ is gitignored. Set false to disable.
    pub replay_capture: Option<bool>,
}

#[derive(Debug, Deserialize, Clone, Default)]
pub struct MemoryConfig {
    /// Path to the SQLite database file (default: ~/.config/muninn/data/muninn.db)
    pub db_path: Option<String>,
    /// Number of recent messages to include in context (default: 10)
    pub recent_messages: Option<usize>,
    /// Maximum number of memories to inject into context (default: 5)
    pub max_memories: Option<usize>,
    /// Enable background memory extraction (default: true)
    pub extraction_enabled: Option<bool>,
    /// Enable background SKILL extraction — distill successful sub-agent
    /// trajectories into reusable procedural skills (default: true).
    pub skill_extraction_enabled: Option<bool>,
    /// Enable background consolidation/decay (default: true)
    pub consolidation_enabled: Option<bool>,
    /// Consolidation interval in seconds (default: 1800 = 30 min)
    pub consolidation_interval_secs: Option<u64>,
    /// Half-life for memory decay in days (default: 14.0)
    pub decay_half_life_days: Option<f64>,
    /// Strength threshold below which memories get archived (default: 0.1)
    pub decay_threshold: Option<f64>,
    /// Time window for grouping messages into episodes, in minutes (default: 60)
    pub episode_window_minutes: Option<i64>,
    /// Ollama API URL for embeddings (default: None — embeddings disabled)
    pub ollama_url: Option<String>,
    /// Ollama model for embeddings (default: "nomic-embed-text")
    pub ollama_model: Option<String>,
    /// Path to a peer database for shared memory lookup (read-only)
    pub peer_db_path: Option<String>,
    /// Enable the skill curator — periodic janitor that archives unused, low-
    /// success, or long-idle skills. Default: true (runs from the existing
    /// maintenance worker cycle, no separate timer).
    pub skill_curator_enabled: Option<bool>,
    /// Skills created longer ago than this with use_count = 0 get archived.
    /// Default: 30.
    pub skill_archive_unused_after_days: Option<i64>,
    /// Skills whose last_used_at is older than this get archived. Default: 90.
    pub skill_archive_idle_after_days: Option<i64>,
    /// Minimum uses before the success-rate check applies. Default: 5.
    pub skill_min_uses_for_quality_check: Option<i64>,
    /// Skills with success_count/use_count below this (after min_uses) get
    /// archived. Default: 0.3.
    pub skill_min_success_rate: Option<f64>,
    /// Enable the per-user dialectic profile. When true, the maintenance worker
    /// distills each known user's top personal memories into an "About <user>"
    /// block that gets injected into the system prompt for that sender's turns.
    /// Default: true.
    pub profile_enabled: Option<bool>,
    /// Minimum personal-scoped memories a user must have before a profile is
    /// generated for them. Default: 10.
    pub profile_min_memories: Option<usize>,
    /// Hard character cap on the generated profile text. Hermes-style: forces
    /// the curator to distill rather than accumulate. Default: 1500.
    pub profile_max_chars: Option<usize>,
    /// Regenerate the profile if the cached one is older than this many hours.
    /// Default: 24.
    pub profile_refresh_after_hours: Option<i64>,
    /// Enable Honcho-style query-aware profile slicing on the hot path. When
    /// true, every turn from a known user makes one extra LLM call (against
    /// the classifier_llm = odin-small in prod) to pick the slice of their
    /// cached profile most relevant to the incoming message, instead of
    /// injecting the full profile. Adds ~300–500ms per turn — leave OFF until
    /// you've observed baseline latency from B1. Default: false.
    pub profile_slicer_enabled: Option<bool>,
    /// Hard char cap on the sliced output. Default: 400.
    pub profile_slice_max_chars: Option<usize>,

    /// Enable the nightly reflective "dream" consolidation pass — a per-channel
    /// LLM reflection over the day's raw exchanges that surfaces durable facts
    /// the per-exchange extractor missed, absolutizes relative dates, and
    /// archives contradicted memories. Runs inside the maintenance worker,
    /// gated to once per `dream_interval_hours`. Default: false (opt-in).
    pub dream_enabled: Option<bool>,
    /// Minimum hours between dream passes per channel. Default: 24.
    pub dream_interval_hours: Option<i64>,
    /// Cap on raw messages fed to one dream pass. Default: 120.
    pub dream_max_messages: Option<usize>,

    /// Enable the failure-review pass: once per ~24h the maintenance worker reads
    /// recent unhealthy/corrected sub-agent runs (the `run_outcomes` ledger, v30)
    /// and distils recurring anti-patterns into "constraint" memories that surface
    /// back via retrieval — closing the failure-learning loop. Default: false
    /// (opt-in; `!review-failures` runs it on demand regardless). The mirror of
    /// the skill loop's success capture.
    pub failure_review_enabled: Option<bool>,

    /// Enable the query-aware memory slicer: an odin-small gate that filters the
    /// retrieved memory candidates down to those actually relevant to the
    /// incoming message before injection (CC's "which to attach" discriminator,
    /// guarding against embedding/keyword false-positives). One extra
    /// classifier call per turn when memories are retrieved. Default: false.
    pub memory_slicer_enabled: Option<bool>,
}

impl LlmConfig {
    pub fn default() -> Self {
        Self {
            api_url: "http://localhost:8080/v1".to_string(),
            model: None,
            api_key: None,
            api_peers: Vec::new(),
            classifier_url: None,
            classifier_model: None,
            classifier_api_key: None,
            fast_url: None,
            fast_model: None,
            fast_api_key: None,
            fallback_peers: Vec::new(),
            fallback_url: None,
            fallback_model: None,
            fallback_api_key: None,
            system_prompt: None,
            workspace_path: None,
            max_tokens: None,
            temperature: None,
            top_p: None,
            top_k: None,
            presence_penalty: None,
            reasoning_budget: None,
            enable_thinking: None,
            log_tool_results: None,
            replay_capture: None,
        }
    }
}

/// Ordered list of workspace files that compose the system prompt.
const WORKSPACE_FILES: &[(&str, &str)] = &[
    ("IDENTITY.md", ""),
    ("SOUL.md", ""),
    ("RULES.md", ""),
    ("SAFETY.md", ""),
    ("HARNESS.md", ""),
    ("USER.md", "## User Context"),
    ("TOOLS.md", "## Environment"),
];

/// Jellyseerr media-request integration. `base_url` + `api_key` reach the
/// Jellyseerr REST API (search/request/status). `approval_channel` is the
/// Matrix room the `media_request` tool pings for a child's request so the
/// admin can approve it; `announce_channel` is a fallback room for the
/// availability poller when a request's originating room is unknown. Secrets
/// (`api_key`) live in `muninn.toml.local`.
#[derive(Debug, Deserialize, Clone)]
pub struct JellyseerrConfig {
    pub enabled: Option<bool>,
    /// Jellyseerr base URL, e.g. "http://host.example:30555".
    pub base_url: String,
    /// Jellyseerr API key (Settings → General → API Key). In `.local`.
    pub api_key: String,
    /// Matrix room id to send child-request approval asks to (admin DM / family
    /// admin room). Absent → child requests are refused with "ask Oz directly".
    pub approval_channel: Option<String>,
    /// Fallback Matrix room id for availability notices when the requesting
    /// room is unknown (e.g. after a restart drops the in-memory watch).
    pub announce_channel: Option<String>,
    /// Availability poll interval in seconds (default 180).
    pub poll_secs: Option<u64>,
}

/// Bazarr subtitle integration (`[tools.bazarr]`). Powers the `subtitles` tool:
/// on-demand search + download + auto-sync of subtitles for a movie already in
/// the library. Absent or `enabled = false` → the tool isn't registered (same
/// opt-in pattern as `[tools.jellyseerr]`). `api_key` lives in `muninn.toml.local`.
#[derive(Debug, Deserialize, Clone)]
pub struct BazarrConfig {
    pub enabled: Option<bool>,
    /// Bazarr base URL, e.g. "http://host.example:30871".
    pub base_url: String,
    /// Bazarr API key (Settings → General → Security → API Key). In `.local`.
    pub api_key: String,
}

/// Jellyfin integration (`[tools.jellyfin]`). Used by the `subtitles` tool to
/// trigger a library scan after downloading a sub, so Jellyfin picks up the new
/// external subtitle file (its real-time monitor misses cross-host NFS writes,
/// and per-item refresh doesn't re-discover external subs). Optional — absent →
/// the tool still downloads, it just won't auto-refresh Jellyfin. `api_key` in
/// `muninn.toml.local`.
#[derive(Debug, Deserialize, Clone)]
pub struct JellyfinConfig {
    /// Jellyfin base URL, e.g. "http://host.example:8097".
    pub base_url: String,
    /// Jellyfin API key (Dashboard → API Keys). In `.local`.
    pub api_key: String,
}

/// Lidarr music-request integration. `base_url` + `api_key` reach Lidarr's REST
/// API directly (there is no music equivalent of Jellyseerr). `root_folder`,
/// `quality_profile`, and `metadata_profile` are optional add-target overrides
/// (by path / name) — absent, the tool auto-picks the first of each from
/// Lidarr. `approval_channel`/`announce_channel` mirror the Jellyseerr block.
/// Secrets (`api_key`) live in `muninn.toml.local`.
#[derive(Debug, Deserialize, Clone)]
pub struct LidarrConfig {
    pub enabled: Option<bool>,
    /// Lidarr base URL, e.g. "http://host.example:31037".
    pub base_url: String,
    /// Lidarr API key (Settings → General → API Key). Optional in the TOML —
    /// if omitted, it's read from the `LIDARR_API_KEY` env var (loaded from
    /// `.env` via dotenvy), keeping the secret out of the hand-synced config.
    pub api_key: Option<String>,
    /// Root folder path for new artists/albums. Absent → first configured.
    pub root_folder: Option<String>,
    /// Quality profile name. Absent → first configured.
    pub quality_profile: Option<String>,
    /// Metadata profile name. Absent → first configured.
    pub metadata_profile: Option<String>,
    /// Matrix room id to send non-owner request approval asks to. Absent →
    /// non-owner requests are refused with "ask the owner directly".
    pub approval_channel: Option<String>,
    /// Fallback Matrix room id for completion notices when the requesting room
    /// is unknown (e.g. after a restart drops the in-memory watch).
    pub announce_channel: Option<String>,
    /// Completion poll interval in seconds (default 180).
    pub poll_secs: Option<u64>,
}

impl Config {
    pub fn load() -> Result<Self> {
        dotenvy::dotenv().ok();

        let path = std::env::var("MUNINN_CONFIG")
            .unwrap_or_else(|_| "muninn.toml".to_string());

        match std::fs::read_to_string(&path) {
            Ok(contents) => toml::from_str(&contents).context("Failed to parse config"),
            Err(_) if std::env::args().any(|a| a == "--tui") => {
                // No config file — use defaults for TUI-only mode
                Ok(Self {
                    matrix: None,
                    tui: Some(TuiConfig {
                        user_name: None,
                        channel_id: None,
                        db_path: None,
                    }),
                    web: None,
                    llm: None,
                    memory: None,
                    tools: None,
                    docs: None,
                    heartbeat: None,
                    alertmanager: None,
                    users: Vec::new(),
                    devices: Vec::new(),
                    voice: None,
                    audio_companion: None,
                    persona_voices: Vec::new(),
                })
            }
            Err(e) => Err(anyhow::anyhow!("Failed to read config file: {path}: {e}")),
        }
    }
}

/// Auto-create workspace/ from workspace.example/ if it doesn't exist.
fn scaffold_workspace(workspace_path: &str) {
    let target = std::path::Path::new(workspace_path);
    if target.is_dir() {
        return;
    }

    let example = std::path::Path::new("workspace.example");
    if !example.is_dir() {
        tracing::debug!("No workspace.example/ to scaffold from");
        return;
    }

    if let Err(e) = std::fs::create_dir_all(target) {
        tracing::warn!("Failed to create workspace directory: {e}");
        return;
    }

    let mut copied = 0;
    if let Ok(entries) = std::fs::read_dir(example) {
        for entry in entries.flatten() {
            let src = entry.path();
            if src.extension().map_or(false, |ext| ext == "md") {
                let dest = target.join(entry.file_name());
                if !dest.exists() {
                    if let Err(e) = std::fs::copy(&src, &dest) {
                        tracing::warn!("Failed to copy {}: {e}", src.display());
                    } else {
                        copied += 1;
                    }
                }
            }
        }
    }

    if copied > 0 {
        tracing::info!("Scaffolded workspace from workspace.example/ ({copied} files)");
    }
}

/// Resolve the default config base directory: ~/.config/muninn/
fn config_base_dir() -> PathBuf {
    if let Some(home) = std::env::var_os("HOME") {
        PathBuf::from(home).join(".config/muninn")
    } else {
        PathBuf::from(".")
    }
}

/// Resolve the data path: explicit config > default ~/.config/muninn/data/
pub fn resolve_data_path(db_path: Option<&str>, store_path: Option<&PathBuf>) -> (String, PathBuf, String) {
    let base = config_base_dir().join("data");

    let db = db_path
        .map(|s| s.to_string())
        .unwrap_or_else(|| base.join("muninn.db").to_string_lossy().to_string());

    let store = store_path
        .cloned()
        .unwrap_or_else(|| base.join("matrix-store"));

    let session_dir = base.to_string_lossy().to_string();

    (db, store, session_dir)
}

/// Resolve the workspace path: explicit config > default ~/.config/muninn/workspace/
pub fn resolve_workspace_path(llm_config: &LlmConfig) -> String {
    if let Some(ref path) = llm_config.workspace_path {
        return path.clone();
    }
    config_base_dir().join("workspace").to_string_lossy().to_string()
}

/// Load workspace markdown files and compose them into a system prompt.
/// Falls back to the inline `system_prompt` from config if workspace is not set.
pub fn load_system_prompt(llm_config: &LlmConfig) -> String {
    let workspace_path = resolve_workspace_path(llm_config);
    let fallback = || llm_config.system_prompt.clone()
        .unwrap_or_else(|| "You are Muninn, a helpful personal AI assistant.".to_string());

    // Auto-scaffold from workspace.example/ on first run
    scaffold_workspace(&workspace_path);

    let path = std::path::Path::new(&workspace_path);
    if !path.is_dir() {
        tracing::warn!("Workspace path does not exist: {workspace_path} — using inline prompt");
        return fallback();
    }

    let mut parts: Vec<String> = Vec::new();

    for (filename, header) in WORKSPACE_FILES {
        let file_path = path.join(filename);
        match std::fs::read_to_string(&file_path) {
            Ok(content) => {
                let trimmed = content.trim();
                if !trimmed.is_empty() {
                    if !header.is_empty() {
                        parts.push(format!("{header}\n\n{trimmed}"));
                    } else {
                        parts.push(trimmed.to_string());
                    }
                }
            }
            Err(_) => {
                tracing::debug!("Workspace file not found (optional): {}", file_path.display());
            }
        }
    }

    if parts.is_empty() {
        tracing::warn!("No workspace files found in {workspace_path} — using inline prompt");
        return fallback();
    }

    let prompt = parts.join("\n\n");
    tracing::info!("System prompt loaded from workspace: {} ({} chars, {} files)", workspace_path, prompt.len(), parts.len());
    prompt
}
