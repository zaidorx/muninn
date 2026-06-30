use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{bail, Result};
use tracing_subscriber::EnvFilter;

mod alertmanager;
mod audio_companion;
mod bot;
mod config;
mod context;
mod devices;
mod dj;
mod docs;
pub(crate) mod embedding;
mod failures;
mod heartbeat;
mod hermes_feed;
mod identity;
mod llm;
mod loop_detector;
mod mcp;
pub(crate) mod media;
mod export;
mod memory;
mod onboarding;
mod map_pins;
mod presence;
mod replay;
mod scheduler;
mod scrub;
mod sessions;
mod task_memory;
mod tools;
mod topic_classifier;
mod transport;
mod tts;

use transport::{IncomingMessage, Transport};

#[tokio::main]
async fn main() -> Result<()> {
    let tui_mode = std::env::args().any(|a| a == "--tui");

    // In TUI mode, redirect logs to a file so they don't corrupt the terminal
    let filter = EnvFilter::from_default_env().add_directive("coabai_muninn=info".parse()?);
    if tui_mode {
        let log_file = std::fs::File::create("data/muninn-tui.log").unwrap_or_else(|_| {
            std::fs::create_dir_all("data").ok();
            std::fs::File::create("data/muninn-tui.log").expect("cannot create log file")
        });
        tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_writer(log_file)
            .with_ansi(false)
            .init();
    } else {
        tracing_subscriber::fmt()
            .with_env_filter(filter)
            .init();
    }

    // CLI subcommand dispatch — runs BEFORE bot init so `export-trajectories`
    // can run alongside a live daemon (read-only SQLite via WAL). Add new
    // subcommands here; default path falls through to the daemon boot below.
    let cli_args: Vec<String> = std::env::args().collect();
    if cli_args.get(1).map(|s| s.as_str()) == Some("export-trajectories") {
        let cfg = config::Config::load()?;
        let memory_cfg = cfg.memory.unwrap_or_default();
        let (db_path, _store_path, data_dir) = config::resolve_data_path(
            memory_cfg.db_path.as_deref(),
            cfg.matrix.as_ref().and_then(|m| m.store_path.as_ref()),
        );
        let args = export::ExportArgs::parse_from_argv(&cli_args[2..], &db_path, &data_dir)?;
        // System prompt is loaded lazily — only materialized when --include-system is set.
        let system_prompt = if args.include_system {
            cfg.llm.as_ref().map(config::load_system_prompt)
        } else {
            None
        };
        return export::run_export(args, system_prompt).await;
    }
    if cli_args.get(1).map(|s| s.as_str()) == Some("replay") {
        let cfg = config::Config::load()?;
        let default_api_url = cfg
            .llm
            .as_ref()
            .map(|l| l.api_url.clone())
            .unwrap_or_else(|| "http://localhost:8080/v1".to_string());
        let args = replay::ReplayArgs::parse_from_argv(&cli_args[2..], &default_api_url)?;
        return replay::run_replay(args).await;
    }

    let mut cfg = config::Config::load()?;

    // --- Resolve data paths (default: ~/.config/muninn/data/) ---
    let memory_cfg = cfg.memory.get_or_insert(config::MemoryConfig::default());
    let (db_path, store_path, data_dir) = config::resolve_data_path(
        memory_cfg.db_path.as_deref(),
        cfg.matrix.as_ref().and_then(|m| m.store_path.as_ref()),
    );
    memory_cfg.db_path = Some(db_path);
    if let Some(ref mut matrix_cfg) = cfg.matrix {
        matrix_cfg.store_path = Some(store_path);
    }
    tracing::info!("Data directory: {data_dir}");

    let tui_mode = tui_mode || cfg.tui.is_some();

    // Single-instance lock. Advisory flock on a pidfile in the data dir, so a
    // second daemon (orphan, double-launch, manual debug run) refuses to boot
    // against the same DB + Matrix session. TUI mode is exempt — the TUI
    // expects to coexist with the running daemon. Lock is held by `_pid_lock`
    // until process exit (kernel releases it on close, no manual cleanup).
    let _pid_lock: Option<std::fs::File> = if tui_mode {
        None
    } else {
        use fs4::fs_std::FileExt;
        let pid_path = std::path::Path::new(&data_dir).join("coabai-muninn.pid");
        let f = std::fs::OpenOptions::new()
            .create(true).read(true).write(true).truncate(false)
            .open(&pid_path)?;
        let acquired = f.try_lock_exclusive().map_err(|e| anyhow::anyhow!(e))?;
        if !acquired {
            let mut held_pid = String::new();
            use std::io::Read;
            let _ = (&f).read_to_string(&mut held_pid);
            bail!(
                "Another coabai-muninn instance is already running (lockfile {} held by PID {}). \
                 Refusing to start a second instance.",
                pid_path.display(),
                held_pid.trim(),
            );
        }
        use std::io::{Seek, SeekFrom, Write};
        (&f).set_len(0).ok();
        (&f).seek(SeekFrom::Start(0)).ok();
        (&f).write_all(format!("{}\n", std::process::id()).as_bytes()).ok();
        tracing::info!("Single-instance lock acquired: {}", pid_path.display());
        Some(f)
    };

    let (tx, rx) = tokio::sync::mpsc::channel::<IncomingMessage>(256);
    let mut transports: HashMap<String, Arc<dyn Transport>> = HashMap::new();

    // --- Start configured transports ---
    // Skip Matrix and Web when running in TUI-only mode
    if !tui_mode {
        if let Some(matrix_cfg) = cfg.matrix {
            tracing::info!("Starting Matrix transport as {}", matrix_cfg.user_id);
            let t = Arc::new(transport::matrix::MatrixTransport::new(matrix_cfg, &data_dir));
            transports.insert(t.id().to_string(), t.clone());
            let tx_matrix = tx.clone();
            tokio::spawn(async move {
                if let Err(e) = t.run(tx_matrix).await {
                    tracing::error!("Matrix transport error: {e:?}");
                }
            });
        }
        // Web transport constructed AFTER UserRegistry below (it resolves the
        // OIDC subject → canonical user_id); config stashed here like voice.
    }
    let web_cfg = if tui_mode { None } else { cfg.web.clone() };
    // Voice transport (M2). Started outside the tui_mode block since it's a
    // server-side surface, not a console one — TUI sessions can still receive
    // voice events. Constructed AFTER UserRegistry/DeviceRegistry below; we
    // stash its config here and instantiate further down.
    let voice_cfg = cfg.voice.clone();
    let persona_voices = cfg.persona_voices.clone();

    // Native TTS router — speaks directly through HA `tts.speak`, replacing the
    // standalone voice-server (:7799). Enabled by a `[tools.tts]` block plus
    // `ha_url`/`ha_token`. Shared by the speak tool and the voice transport so
    // both go through one code path (and one room→player map). When absent,
    // both fall back to POSTing the voice-server. See handout_voice_server_decommission.
    let tts_router: Option<Arc<tts::TtsRouter>> = cfg.tools.as_ref().and_then(|t| {
        match (&t.tts, &t.ha_url, &t.ha_token) {
            (Some(_), Some(url), Some(tok)) => Some(Arc::new(tts::TtsRouter::new(
                url,
                tok,
                t.tts.as_ref(),
                t.music_rooms.as_ref(),
            ))),
            _ => None,
        }
    });
    if tts_router.is_some() {
        tracing::info!("[tts] native TTS router enabled (direct HA tts.speak)");
    }
    let tui_transport = if tui_mode {
        let tui_cfg = cfg.tui.clone().unwrap_or(config::TuiConfig {
            user_name: None,
            channel_id: None,
            db_path: None,
        });
        let t = Arc::new(transport::tui::TuiTransport::new(tui_cfg));
        transports.insert(t.id().to_string(), t.clone());
        Some(t)
    } else {
        None
    };

    if transports.is_empty() {
        bail!("No transports configured — enable at least [matrix] or [tui] in config, or pass --tui");
    }

    // --- Init LLM client ---
    let llm_config = cfg.llm.ok_or_else(|| anyhow::anyhow!("missing [llm] config section"))?;
    let system_prompt = config::load_system_prompt(&llm_config);
    let llm = Arc::new(llm::LlmClient::new(&llm_config, system_prompt, &data_dir));

    // Secondary client for short, latency-sensitive prompts (topic classifier
    // today). When [llm] classifier_url is set, point a separate LlmClient at
    // it — production wires this to odin-small (Qwen 3.5 4B on :30124) so the
    // 5s classifier timeout stops firing on every voice turn. Falls back to
    // sharing the main client when unset.
    let classifier_llm = match llm_config.classifier_url.as_deref() {
        Some(url) if !url.is_empty() => {
            let mut fast_cfg = llm_config.clone();
            fast_cfg.api_url = url.to_string();
            // Don't inherit the main brain's round-robin peers — the classifier is
            // a different (small) model on its own host, not part of that pool.
            fast_cfg.api_peers = Vec::new();
            // The classifier gets its OWN key (typically none — local odin-small),
            // never the main api_key, so a cloud key can't leak to a local server.
            fast_cfg.api_key = llm_config.classifier_api_key.clone();
            if let Some(model) = llm_config.classifier_model.clone() {
                fast_cfg.model = Some(model);
            }
            tracing::info!(
                "Classifier LLM: {} model={}",
                fast_cfg.api_url,
                fast_cfg.model.as_deref().unwrap_or("default")
            );
            Arc::new(llm::LlmClient::new(&fast_cfg, String::new(), &data_dir))
        }
        _ => llm.clone(),
    };

    // FAST-tier client for the main conversational turn + sub-agent dispatch
    // (model routing). Built WITH the full system prompt (unlike classifier_llm,
    // which is empty). When [llm] fast_url is set, production points it at
    // odin-small (Gemma 4 26B-A4B MoE on :30124) — the fast, multimodal,
    // perfect-tool-calling default tier. `llm` (api_url) becomes the QUALITY
    // tier (Qwen3.6-27B :30123), used only on escalated turns. Falls back to
    // sharing `llm` when unset, so routing is a no-op without config.
    let fast_llm = match llm_config.fast_url.as_deref() {
        Some(url) if !url.is_empty() => {
            let mut fast_cfg = llm_config.clone();
            fast_cfg.api_url = url.to_string();
            // FAST tier is a different model on its own host — don't inherit the
            // main brain's round-robin peers.
            fast_cfg.api_peers = Vec::new();
            fast_cfg.api_key = llm_config.fast_api_key.clone();
            if let Some(model) = llm_config.fast_model.clone() {
                fast_cfg.model = Some(model);
            }
            tracing::info!(
                "Model routing ON — FAST tier: {} model={} | QUALITY tier: {} model={}",
                fast_cfg.api_url,
                fast_cfg.model.as_deref().unwrap_or("default"),
                llm_config.api_url,
                llm_config.model.as_deref().unwrap_or("default"),
            );
            Arc::new(llm::LlmClient::new(&fast_cfg, config::load_system_prompt(&llm_config), &data_dir))
        }
        _ => llm.clone(),
    };

    // --- Init memory system ---
    let mut memory_config = cfg.memory.unwrap_or_default();

    // In TUI mode: use separate database, with Matrix DB as peer for shared memories
    if tui_mode {
        let tui_db = cfg.tui.as_ref()
            .and_then(|t| t.db_path.clone())
            .unwrap_or_else(|| "./data/muninn-tui.db".to_string());
        let matrix_db = memory_config.db_path.clone()
            .unwrap_or_else(|| "./data/muninn.db".to_string());
        memory_config.peer_db_path = Some(matrix_db);
        memory_config.db_path = Some(tui_db);
    }

    let memory = Arc::new(memory::Memory::open(&memory_config, llm.clone())?);

    // --- Init identity registry (M1a) ---
    // Shares data/muninn.db with the memory store. Memory::open ran the v19
    // migration that created the `users` table; we just open a separate
    // connection and seed from `[[users]]` in muninn.toml. Wired through
    // BotCore so future phases (voice transport, role-filtered ToolRegistry)
    // can resolve user_id from a Matrix mxid or pyannote-id label.
    let identity_db_path = memory_config.db_path.clone()
        .unwrap_or_else(|| "./data/muninn.db".to_string());
    let user_registry = Arc::new(
        identity::UserRegistry::open(&identity_db_path, &cfg.users)?
    );

    // --- Init auth_events audit store (M3c) ---
    // Append-only audit log on the same data/muninn.db. Receives one row
    // per unknown encounter and per onboarding state transition. Used by
    // BotCore::handle_unknown_message and (later) the approval flow.
    let auth_events = Arc::new(
        identity::AuthEventStore::open(&identity_db_path)?
    );

    // --- Init device registry (M1b) ---
    // In-memory, loaded from `[[devices]]` in muninn.toml. Maps stable
    // device_id → room → media_player. Phase M2 voice transport uses this
    // to set `channel_id = device_id` and route TTS replies via the
    // device's media_player.
    let device_registry = Arc::new(devices::DeviceRegistry::from_config(&cfg.devices));

    // --- Init Context Provider (sensor-fusion spine) ---
    // Unifies "what's true about this person, right now?" (time/surface/
    // location/presence) for the suggest router + future consumers. Reads HA
    // via `[tools] ha_url/ha_token` and the per-user `device_tracker`/`ble_id`
    // on `[[users]]`. See docs/DESIGN-context-provider.md.
    let context_provider = {
        let (ha_url, ha_token) = cfg
            .tools
            .as_ref()
            .map(|t| (t.ha_url.as_deref(), t.ha_token.as_deref()))
            .unwrap_or((None, None));
        Arc::new(context::ContextProvider::new(ha_url, ha_token, &cfg.users))
    };

    // --- Ephemeral session store (M3a) ---
    // RAM-only conversation state for unknown speakers. TTL = 5 min, bounded
    // turn buffer = 16 (8 user/assistant pairs). Purge worker ticks every
    // half-TTL so the worst-case lag between TTL and actual eviction is
    // bounded at 50%.
    let ephemeral_ttl = std::time::Duration::from_secs(5 * 60);
    let ephemeral_sessions = sessions::EphemeralSessionStore::new(ephemeral_ttl, 16);
    sessions::spawn_purge_worker(ephemeral_sessions.clone(), ephemeral_ttl / 2);

    // --- Radio-host ("DJ") state ---
    // Shared on/off-per-player state, toggled by the music tool's `dj` action
    // and acted on by the DJ worker (spawned below). Only created when
    // `[tools.dj] enabled = true`.
    let dj_state = cfg
        .tools
        .as_ref()
        .and_then(|t| t.dj.as_ref())
        .filter(|d| d.enabled.unwrap_or(false))
        .map(|_| dj::DjState::load(std::path::Path::new(&data_dir).join("dj_state.json")));

    // --- Voice transport (M2) ---
    // Listens for ambient speech events from voice-hub over HTTP. Resolves
    // pyannote_id → user_id and device_id → room via the registries above,
    // then pushes IncomingMessage into the BotCore mpsc just like the other
    // transports. Skipped in TUI-only mode.
    if !tui_mode {
        if let Some(vc) = voice_cfg {
            let t = Arc::new(transport::voice::VoiceTransport::new(
                &vc,
                persona_voices.clone(),
                user_registry.clone(),
                device_registry.clone(),
                tts_router.clone(),
            ));
            transports.insert(t.id().to_string(), t.clone());
            let tx_voice = tx.clone();
            tokio::spawn(async move {
                if let Err(e) = t.run(tx_voice).await {
                    tracing::error!("Voice transport error: {e:?}");
                }
            });
        }
    }

    // --- Web chat transport ---
    // Browser chat surface (chat.example.com). Constructed here so it can
    // resolve the authenticated OIDC subject to a canonical user via the
    // registry — otherwise web users land as role `unknown`.
    if let Some(wc) = web_cfg {
        let mut wt = transport::web::WebTransport::new(&wc, user_registry.clone());
        // Enable the family map's /map/people live people layer when HA presence
        // is configured. Server-side gate = presence_map_allowed_users (canonical
        // user_ids); the auth `map_family` role gates the front-end.
        if let Some(tc) = cfg.tools.as_ref() {
            if let (Some(ha_url), Some(ha_token)) = (&tc.ha_url, &tc.ha_token) {
                let engine = Arc::new(presence::PresenceEngine::from_config(
                    ha_url,
                    ha_token,
                    &cfg.users,
                    tc.presence_stale_secs,
                    tc.presence_colocate_meters,
                ));
                let allowed = tc.presence_map_allowed_users.clone().unwrap_or_default();
                wt = wt.with_map_presence(engine, allowed);
                // Custom pins (dropped places) share the same allowlist. Stored
                // in data/muninn.db alongside the memory + identity tables.
                match map_pins::PinStore::open(&identity_db_path) {
                    Ok(store) => wt = wt.with_map_pins(Arc::new(store)),
                    Err(e) => tracing::warn!("map pins disabled: {e:#}"),
                }
            }
        }
        let t = Arc::new(wt);
        transports.insert(t.id().to_string(), t.clone());
        let tx_web = tx.clone();
        tokio::spawn(async move {
            if let Err(e) = t.run(tx_web).await {
                tracing::error!("Web transport error: {e:?}");
            }
        });
    }

    // --- Init media queue (camera → bot image passing) ---
    let media_queue = media::new_media_queue();
    let job_queue = media::new_job_queue();

    // --- Init tools ---
    // Inner tools: available to the sub-agent, NOT directly to the main LLM.
    let mut inner_tools = tools::ToolRegistry::new();
    // Per-task working memory (fixes sub-agent statelessness): the sub-agent can
    // read/write it explicitly, and it's auto-carried into each run. Backed by
    // runtime_kv via the shared Memory handle.
    inner_tools.register(Arc::new(tools::scratchpad::ScratchpadTool::new(memory.clone())));
    let mut transcribe_helper: Option<Arc<tools::transcribe::TranscribeTool>> = None;
    // Shared media-request state (pending approvals + availability watches),
    // declared out here so both the `media_request` tool (registered inside the
    // tools block) and the availability poller (spawned later) share one Arc.
    let media_state = tools::media_request::MediaState::new();
    // Same pattern for music requests (Lidarr): shared between the
    // `music_request` tool and its completion poller.
    let music_req_state = tools::music_request::MusicReqState::new();
    if let Some(tools_cfg) = &cfg.tools {
        if let Some(searxng_url) = &tools_cfg.searxng_url {
            let max_results = tools_cfg.search_max_results.unwrap_or(5);
            inner_tools.register(Arc::new(
                tools::web_search::WebSearchTool::new(searxng_url, max_results),
            ));
        }
        if tools_cfg.shell_enabled.unwrap_or(false) {
            inner_tools.register(Arc::new(
                tools::shell::ShellTool::new(
                    llm.clone(),
                    tools_cfg.shell_timeout_secs,
                    tools_cfg.shell_sandbox_hosts.clone().unwrap_or_default(),
                    tools_cfg.shell_ssh_remote_allowlist.clone().unwrap_or_default(),
                    tools_cfg.shell_protected_hosts.clone().unwrap_or_default(),
                    tools_cfg.shell_adb_full_access.unwrap_or(false),
                    tools_cfg.shell_local_full_access.unwrap_or(false),
                ),
            ));
        }
        if tools_cfg.calculate_enabled.unwrap_or(true) {
            inner_tools.register(Arc::new(
                tools::calculate::CalculateTool::new(tools_cfg.calculate_timeout_secs),
            ));
        }
        // ComfyUI image generation (with optional HA access for camera img2img).
        // Held in an Arc so the `mastodon` tool can share the same instance for
        // synchronous (non-chat) image generation on scheduled posts.
        let imagine_tool: Option<Arc<tools::imagine::ImagineTool>> =
            if let Some(comfy_url) = &tools_cfg.comfy_url {
                let t = Arc::new(tools::imagine::ImagineTool::new(
                    comfy_url,
                    tools_cfg.comfy_url_ideogram.as_deref(),
                    tools_cfg.ha_url.as_deref(),
                    tools_cfg.ha_token.as_deref(),
                    media_queue.clone(),
                    job_queue.clone(),
                ));
                inner_tools.register(t.clone());
                Some(t)
            } else {
                None
            };
        // Mastodon posting (daily "on this day" history posts + ad-hoc). Shares
        // the imagine instance for image generation; admin-only at role gate.
        if let Some(mast) = &tools_cfg.mastodon {
            if mast.enabled.unwrap_or(false) {
                inner_tools.register(Arc::new(tools::mastodon::MastodonTool::new(
                    &mast.instance_url,
                    &mast.access_token,
                    imagine_tool.clone(),
                )));
            }
        }
        // Weather tool — always registered (falls back to Open-Meteo if HA unavailable)
        inner_tools.register(Arc::new(
            tools::weather::WeatherTool::new(
                tools_cfg.ha_url.as_deref(),
                tools_cfg.ha_token.as_deref(),
            ),
        ));
        // Maps tools (geocode + route) — self-hosted OSM stack on .46 (Nominatim +
        // Valhalla behind Caddy). Tiles are planet-wide but geocode/route cover
        // NB/NS/PEI/Cuba. Always registered; base URL overridable via `maps_url`.
        {
            let maps_base = tools_cfg.maps_url.as_deref().unwrap_or("http://localhost:8090");
            inner_tools.register(Arc::new(tools::maps::GeocodeTool::new(maps_base)));
            inner_tools.register(Arc::new(tools::maps::RouteTool::new(maps_base, media_queue.clone())));
        }
        // (Live prices now come from the `ibkr-mcp` MCP server's get_quote — the
        // authoritative IBKR feed — not a native tool. The old Yahoo/Stooq `quote`
        // tool was retired 2026-06-05 in favour of it.)
        // Home Assistant tools (smart home control + camera vision) — require HA config.
        // The legacy single `home` tool was split into `home_query` (read) and
        // `home_action` (write) at M1c so M1d's role-based ToolRegistry filter
        // can gate write access without losing read.
        if let (Some(ha_url), Some(ha_token)) = (&tools_cfg.ha_url, &tools_cfg.ha_token) {
            inner_tools.register(Arc::new(
                tools::home::HomeQueryTool::new(ha_url, ha_token, classifier_llm.clone()),
            ));
            inner_tools.register(Arc::new(
                tools::home::HomeActionTool::new(ha_url, ha_token, classifier_llm.clone()),
            ));
            // Presence: who/what is where + co-location + nearest car. Shared
            // brain for location-aware actions and (later) the map's people layer.
            if tools_cfg.presence_enabled.unwrap_or(true) {
                inner_tools.register(Arc::new(tools::presence::PresenceTool::new(
                    ha_url,
                    ha_token,
                    &cfg.users,
                    tools_cfg.presence_stale_secs,
                    tools_cfg.presence_colocate_meters,
                )));
            }
            let llm_model = llm_config.model.as_deref().unwrap_or("default");
            inner_tools.register(Arc::new(
                tools::camera::CameraTool::new(ha_url, ha_token, &llm_config.api_url, llm_model, media_queue.clone()),
            ));
            // Music Assistant control (play/pause/volume/favorites/dislike/transfer).
            inner_tools.register(Arc::new(
                tools::music::MusicTool::new(
                    ha_url,
                    ha_token,
                    tools_cfg.music_assistant_config_entry_id.as_deref(),
                    tools_cfg.music_default_player.as_deref(),
                    tools_cfg.music_rooms.as_ref(),
                    memory.clone(),
                    device_registry.clone(),
                    dj_state.clone(),
                ),
            ));
            // Photo slideshow control (show/hide Immich photos on a display).
            inner_tools.register(Arc::new(
                tools::photos::PhotosTool::new(
                    ha_url,
                    ha_token,
                    tools_cfg.photo_displays.as_ref(),
                ),
            ));
            // Live camera feed on a TV/display (go2rtc HLS → esphome-android video).
            inner_tools.register(Arc::new(
                tools::camera_display::ShowCameraTool::new(
                    ha_url,
                    ha_token,
                    tools_cfg.go2rtc_url.as_deref(),
                    tools_cfg.cameras.as_ref(),
                    tools_cfg.camera_displays.as_ref(),
                ),
            ));
        }
        // Media request tool — Jellyseerr search/request → Radarr/Sonarr →
        // Jellyfin. Independent of HA. Child requests are queued for owner
        // approval (pinged to `approval_channel`); admin/adult go straight
        // through. Registered only when `[tools.jellyseerr] enabled = true`.
        if let Some(js) = &tools_cfg.jellyseerr {
            if js.enabled.unwrap_or(false) {
                let approval_transport = js
                    .approval_channel
                    .as_ref()
                    .and_then(|_| transports.get("matrix").cloned());
                inner_tools.register(Arc::new(
                    tools::media_request::MediaRequestTool::new(
                        &js.base_url,
                        &js.api_key,
                        user_registry.clone(),
                        media_state.clone(),
                        approval_transport,
                        js.approval_channel.clone(),
                    ),
                ));
            }
        }
        // Subtitles tool — Bazarr on-demand subtitle search/download/sync for a
        // movie already in the library. Independent of HA. Registered only when
        // `[tools.bazarr] enabled = true`.
        if let Some(bz) = &tools_cfg.bazarr {
            if bz.enabled.unwrap_or(false) {
                // Optional Jellyfin link → auto-scan after a download so the new
                // sub shows up without a manual library scan.
                let jf = tools_cfg
                    .jellyfin
                    .as_ref()
                    .map(|j| (j.base_url.clone(), j.api_key.clone()));
                // Matrix transport → a whole-season/series fetch too big for an
                // inline reply runs in the background and posts back when done.
                inner_tools.register(Arc::new(
                    tools::subtitles::SubtitlesTool::new(
                        &bz.base_url,
                        &bz.api_key,
                        jf,
                        transports.get("matrix").cloned(),
                    ),
                ));
            }
        }
        // Music request tool — Lidarr album/artist search/request → Jellyfin
        // music library. The music *arr has no Jellyseerr-style portal, so this
        // talks to Lidarr directly. Same owner-approval gate as media_request.
        // Registered only when `[tools.lidarr] enabled = true`.
        if let Some(la) = &tools_cfg.lidarr {
            // API key: config wins, else the LIDARR_API_KEY env var (.env).
            let lidarr_key = la
                .api_key
                .clone()
                .or_else(|| std::env::var("LIDARR_API_KEY").ok());
            if la.enabled.unwrap_or(false) && lidarr_key.is_none() {
                tracing::warn!(
                    "[music_request] [tools.lidarr] enabled but no api_key (TOML) / LIDARR_API_KEY (env) — tool NOT registered"
                );
            }
            if let (true, Some(api_key)) = (la.enabled.unwrap_or(false), lidarr_key) {
                let approval_transport = la
                    .approval_channel
                    .as_ref()
                    .and_then(|_| transports.get("matrix").cloned());
                inner_tools.register(Arc::new(
                    tools::music_request::MusicRequestTool::new(
                        &la.base_url,
                        &api_key,
                        la.root_folder.clone(),
                        la.quality_profile.clone(),
                        la.metadata_profile.clone(),
                        user_registry.clone(),
                        music_req_state.clone(),
                        approval_transport,
                        la.approval_channel.clone(),
                    ),
                ));
            }
        }
        // Speak tool — native HA tts.speak router when configured, else the
        // standalone voice-server. Registered if either path is available.
        if tts_router.is_some() || tools_cfg.voice_server_url.is_some() {
            inner_tools.register(Arc::new(
                tools::speak::SpeakTool::new(
                    tools_cfg.voice_server_url.as_deref(),
                    tts_router.clone(),
                ),
            ));
        }
        // STT (transcribe tool) — also used by BotCore for auto-transcribing incoming audio.
        if let Some(stt_url) = &tools_cfg.stt_url {
            let token = tools_cfg.stt_token.as_deref().or(tools_cfg.ha_token.as_deref());
            let language = tools_cfg.stt_language.as_deref().unwrap_or("en");
            let model = tools_cfg.stt_model.as_deref();
            inner_tools.register(Arc::new(
                tools::transcribe::TranscribeTool::new(stt_url, token, language, model),
            ));
            transcribe_helper = Some(Arc::new(
                tools::transcribe::TranscribeTool::new(stt_url, token, language, model),
            ));
        }
        // Email tool — IMAP read/search + SMTP send over configured mailboxes
        // (`[tools.email]`, default gateway example.com/Mailcow). Independent of
        // HA. Registered only when enabled AND at least one account is present.
        // Admin-only at the role gate (tools::agent::role_allows).
        if let Some(email_cfg) = &tools_cfg.email {
            if email_cfg.enabled.unwrap_or(false) {
                match tools::email::EmailTool::new(llm.clone(), memory.clone(), &email_cfg.accounts) {
                    Some(tool) => inner_tools.register(Arc::new(tool)),
                    None => tracing::warn!(
                        "[tools.email] enabled but no usable accounts — email tool not registered"
                    ),
                }
            }
        }
        // Calendar tool — appointments + timed reminders (`[tools.calendar]`,
        // SOGo CalDAV on example.com by default). The reminder worker is spawned
        // separately below. Admin-only at the role gate.
        if let Some(cal_cfg) = &tools_cfg.calendar {
            if cal_cfg.enabled.unwrap_or(false) {
                match tools::calendar::CalendarTool::new(
                    llm.clone(),
                    memory.clone(),
                    &cal_cfg.accounts,
                    cal_cfg.default_reminders.as_deref(),
                ) {
                    Some(tool) => inner_tools.register(Arc::new(tool)),
                    None => tracing::warn!(
                        "[tools.calendar] enabled but no usable accounts — calendar tool not registered"
                    ),
                }
            }
        }
        // Contacts tool — CardDAV name→email/phone over SOGo (`[tools.contacts]`).
        // Admin-only at the role gate. ContactsTool::new warns on misconfig.
        if let Some(contacts_cfg) = &tools_cfg.contacts {
            if contacts_cfg.enabled.unwrap_or(false) {
                if let Some(tool) = tools::contacts::ContactsTool::new(contacts_cfg) {
                    inner_tools.register(Arc::new(tool));
                }
            }
        }
        // YouTube tool — transcript→summary via yt-dlp (`[tools.youtube]`).
        // admin/adult. Registered only when enabled; needs yt-dlp on the host.
        if let Some(yt_cfg) = &tools_cfg.youtube {
            if yt_cfg.enabled.unwrap_or(false) {
                if let Some(tool) = tools::youtube::YoutubeTool::new(llm.clone(), yt_cfg) {
                    inner_tools.register(Arc::new(tool));
                }
            }
        }
        // Deep research tool — plan→search→fetch→synthesize (`[tools.research]`),
        // reuses [tools] searxng_url. admin/adult; slow → background via !bg.
        // Reuses the [memory] Ollama embedder for relevance-based context
        // compression (chunks each page, keeps what's relevant to the query).
        if let Some(research_cfg) = &tools_cfg.research {
            if research_cfg.enabled.unwrap_or(false) {
                let research_embedder = memory_config.ollama_url.as_ref().map(|url| {
                    let model = memory_config
                        .ollama_model
                        .clone()
                        .unwrap_or_else(|| "nomic-embed-text".to_string());
                    Arc::new(embedding::EmbeddingClient::new(url.clone(), model))
                });
                if let Some(tool) = tools::research::ResearchTool::new(
                    llm.clone(),
                    tools_cfg.searxng_url.as_deref(),
                    research_cfg,
                    research_embedder,
                ) {
                    inner_tools.register(Arc::new(tool));
                }
            }
        }
    }
    // Huginn code-delegation tool (`[tools.huginn]`). Publishes coding jobs onto
    // the NATS work-queue for the Huginn worker; the result is posted back to the
    // room when it finishes. Admin-only. Registered only when enabled.
    if let Some(hc) = cfg.tools.as_ref().and_then(|t| t.huginn.as_ref()) {
        if hc.enabled.unwrap_or(false) {
            let token = hc
                .token
                .clone()
                .or_else(|| std::env::var("HUGINN_WORKER_TOKEN").ok());
            let nats_url = hc
                .nats_url
                .clone()
                .unwrap_or_else(|| "nats://localhost:4222".to_string());
            let subject = hc.subject.clone().unwrap_or_else(|| "huginn.tasks".to_string());
            inner_tools.register(Arc::new(tools::code_task::CodeTaskTool::new(
                nats_url.clone(),
                subject,
                token.clone(),
                user_registry.clone(),
                transports.get("matrix").cloned(),
            )));
            // Mid-flight steering for jobs the tool above started.
            inner_tools.register(Arc::new(tools::code_task::CodeTaskSteerTool::new(
                nats_url,
                token,
                user_registry.clone(),
            )));
        }
    }

    // Progress breadcrumb tool — meta-agent only. Emits m.notice to the room
    // between plan steps so the user sees progress without a plan dump.
    inner_tools.register(Arc::new(tools::progress::ProgressTool));

    // Memory lookup — STEP 0 for identity-class questions. Wraps the hybrid
    // FTS5+vector retrieval already used by build_context, exposed as a
    // first-class tool so the sub-agent consults memory before shell/home/web.
    inner_tools.register(Arc::new(
        tools::memory_lookup::MemoryLookupTool::new(memory.clone()),
    ));

    // Schedule tool — create cron-driven recurring sub-agent tasks. The actual
    // firing happens in the tick worker spawned below; this tool only persists
    // the schedule row.
    inner_tools.register(Arc::new(
        tools::schedule::ScheduleTool::new(llm.clone(), memory.clone()),
    ));

    // Identity tool — removable persona overlay ("identify as Kal-El"). Persisted
    // in runtime_kv, applied as the per-turn system-prompt addendum on every
    // surface. Admin-only (role_allows). See tools/identity.rs.
    inner_tools.register(Arc::new(
        tools::identity::IdentityTool::new(memory.clone()),
    ));

    // Workspace-edit tool — self-heal operational config + durable edits to
    // Muninn's own persona files (SAFETY.md hard-protected, backups, announced).
    // Admin-only (role_allows). See tools/workspace_edit.rs.
    inner_tools.register(Arc::new(
        tools::workspace_edit::WorkspaceEditTool::new(
            std::path::PathBuf::from(config::resolve_workspace_path(&llm_config)),
        ),
    ));

    // Self-restart tool — bounce own systemd service (detached timer) to apply
    // durable base-prompt edits. Admin-only (role_allows). See tools/self_restart.rs.
    inner_tools.register(Arc::new(
        tools::self_restart::SelfRestartTool::new(memory.clone()),
    ));

    // Sandbox development tools — TUI-only. These are dev-workstation
    // primitives (scaffold a project, write/run code) that don't belong in
    // Matrix family conversations. Gated on tui_mode so the daemon's
    // sub-agent surface stays unchanged.
    if tui_mode {
        let sandbox_path = cfg.tools.as_ref()
            .and_then(|t| t.sandbox_path.as_deref());
        let sandbox_root = tools::sandbox::root(sandbox_path);
        inner_tools.register(Arc::new(tools::project::ProjectTool::new(sandbox_root.clone())));
        inner_tools.register(Arc::new(tools::file_write::FileWriteTool::new(sandbox_root.clone())));
        inner_tools.register(Arc::new(tools::file_read::FileReadTool::new(sandbox_root.clone())));
        inner_tools.register(Arc::new(tools::file_list::FileListTool::new(sandbox_root.clone())));
        inner_tools.register(Arc::new(tools::code_run::CodeRunTool::new(sandbox_root)));
    }

    // --- Init MCP servers ---
    let mcp_manager = if let Some(tools_cfg) = &cfg.tools {
        if let Some(mcp_servers) = &tools_cfg.mcp_servers {
            let mut manager = mcp::McpManager::new();
            for server_cfg in mcp_servers {
                if let Err(e) = manager.add_server(server_cfg).await {
                    tracing::warn!("Skipping MCP server '{}': {}", server_cfg.name, e);
                }
            }
            if manager.server_count() > 0 {
                tracing::info!("MCP: {} server(s), {} tool(s)", manager.server_count(), manager.tool_count());
                Some(manager)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    // Collect all tool names for TUI display (before inner_tools is consumed)
    let all_tool_names: Vec<String> = {
        let mut names: Vec<String> = inner_tools.definitions()
            .iter()
            .map(|d| d.function.name.clone())
            .collect();
        names.insert(0, "agent".to_string());
        names
    };

    // Main registry: the agent router PLUS the flattened hot tools (lever A).
    let ha_allowed_users = cfg.tools.as_ref()
        .and_then(|t| t.ha_allowed_users.clone())
        .unwrap_or_default();
    if !ha_allowed_users.is_empty() {
        tracing::info!("HA tools restricted to: {:?}", ha_allowed_users);
    }

    // Open-house mode (Oz 2026-06-23): widen the house-control surface to every
    // speaker — see `tools::agent::role_allows`. Off by default; loud when on.
    let open_house = cfg.tools.as_ref().and_then(|t| t.open_house).unwrap_or(false);
    crate::tools::agent::set_open_house(open_house);
    if open_house {
        tracing::warn!(
            "OPEN-HOUSE MODE ON: any speaker may control the house ({:?}); camera + memory_lookup + admin tools stay gated",
            crate::tools::agent::OPEN_HOUSE_TOOLS,
        );
    }

    // Lever A — flatten the high-frequency voice tools onto the main registry
    // so the main LLM calls them DIRECTLY (no agent-hop, no ~11K-token
    // sub-agent context, ~half the LLM round-trips on a hot command). The same
    // Arc instances stay in `inner_tools` for the sub-agent (long-tail /
    // multi-step tasks). Grab them BEFORE `inner_tools` moves into AgentTool.
    // Role/HA gating for these is enforced at the main loop
    // (BotCore::execute_gated + visible_tool_defs) via the shared gate, so
    // flattening never widens access.
    const FLATTENED_TOOLS: &[&str] = &[
        "weather", "music", "home_query", "home_action",
        "calculate", "transcribe", "progress",
        // `photos` is flattened so "show my photos on the <place>" routes on the
        // user's raw words — the sub-agent paraphrase made the LLM pick
        // home_query instead.
        "photos",
        // `media_request` is flattened for the same reason: "grab/get/download
        // <title>" was being answered conversationally instead of delegated to
        // the sub-agent (observed 2026-06-07: "grab the way of the dragon" got a
        // direct chat reply, no request placed). Direct exposure routes it.
        "media_request",
        // `music_request` flattened for the same reason as media_request: "grab
        // the album <X>" must route to the tool, not get answered conversationally.
        "music_request",
        // maps: "how far to X" / "where is Y" should route directly, not via the agent hop.
        "geocode", "route",
    ];
    let flattened: Vec<Arc<dyn tools::Tool>> = FLATTENED_TOOLS
        .iter()
        .filter_map(|n| inner_tools.get(n))
        .collect();
    tracing::info!(
        "Flattened {} hot tool(s) onto the main LLM: {:?}",
        flattened.len(),
        flattened.iter().map(|t| t.name()).collect::<Vec<_>>()
    );

    // Infrastructure map injected into the sub-agent system prompt so it reaches
    // known LAN services directly instead of guessing IPs / nmap-scanning the
    // subnet (the 2026-06-03 "235s flailing for Frigate" incident). Sourced from
    // config; Frigate falls back to the known prod host when unset.
    let infra_prompt = {
        let frigate_url = cfg
            .tools
            .as_ref()
            .and_then(|t| t.frigate_url.clone())
            .unwrap_or_else(|| "http://localhost:5000".to_string());
        let ha_line = cfg
            .tools
            .as_ref()
            .and_then(|t| t.ha_url.clone())
            .map(|u| {
                format!(
                    "- Home Assistant: {u} — but query/control HA ONLY through the \
                     `home_query`/`home_action` tools, never curl it directly.\n"
                )
            })
            .unwrap_or_default();
        format!(
            "# Infrastructure (known service endpoints — do NOT guess, ping, nmap, or mDNS-probe for these)\n\
             \n\
             When a task needs one of these services, use the endpoint below directly:\n\
             - Frigate NVR (ALL cameras + stream health): {frigate_url} — per-camera status via \
             `curl -s --max-time 5 {frigate_url}/api/stats`. A stream is DOWN only when its \
             `camera_fps` is 0 (`detection_fps` 0 is normal when there is no motion). Snapshot \
             image: {frigate_url}/api/CAMERA_NAME/latest.jpg. Frigate runs ONLY here.\n\
             - Odin LLM API: {odin}.\n\
             {ha_line}\
             \n",
            frigate_url = frigate_url,
            odin = llm_config.api_url,
            ha_line = ha_line,
        )
    };

    let mut tool_registry = tools::ToolRegistry::new();
    tool_registry.register(Arc::new(
        tools::agent::AgentTool::new(
            llm.clone(),
            fast_llm.clone(),
            inner_tools,
            mcp_manager,
            ha_allowed_users.clone(),
            memory.skill_extraction_sender(),
            Some(memory.clone()),
            user_registry.clone(),
            infra_prompt,
        ),
    ));
    for t in flattened {
        tool_registry.register(t);
    }
    let tool_registry = Arc::new(tool_registry);

    // --- Start docs server ---
    let docs_port = cfg.docs.as_ref().and_then(|d| d.port).unwrap_or(7790);
    docs::spawn_docs_server(docs_port, memory.clone());

    // --- Start heartbeat worker ---
    if let Some(hb_cfg) = cfg.heartbeat {
        if hb_cfg.enabled.unwrap_or(false) {
            let workspace_path = config::resolve_workspace_path(&llm_config);
            let transport_id = hb_cfg.transport.as_deref().unwrap_or("matrix");
            if let Some(transport) = transports.get(transport_id) {
                heartbeat::spawn_heartbeat_worker(
                    hb_cfg,
                    workspace_path,
                    llm.clone(),
                    tool_registry.clone(),
                    transport.clone(),
                    memory.clone(),
                );
            } else {
                tracing::warn!("Heartbeat transport '{}' not found — heartbeat disabled", transport_id);
            }
        }
    }

    // --- Start Alertmanager webhook receiver ---
    // Prometheus Alertmanager → here → Matrix ops room. See project_infra_monitoring.
    if let Some(am_cfg) = cfg.alertmanager {
        if am_cfg.enabled.unwrap_or(false) {
            let transport_id = am_cfg.transport.as_deref().unwrap_or("matrix");
            if let Some(transport) = transports.get(transport_id) {
                let port = am_cfg.port.unwrap_or(7793);
                alertmanager::spawn_alertmanager_server(
                    port,
                    am_cfg.bearer_token.unwrap_or_default(),
                    am_cfg.room_id,
                    transport.clone(),
                    am_cfg.remediation,
                );
            } else {
                tracing::warn!("Alertmanager transport '{}' not found — webhook disabled", transport_id);
            }
        }
    }

    // --- Start schedule tick worker ---
    scheduler::spawn_scheduler_worker(
        memory.clone(),
        tool_registry.clone(),
        transports.clone(),
    );

    // --- Start calendar reminder worker (only if calendar is enabled) ---
    if let Some(cal_cfg) = cfg.tools.as_ref().and_then(|t| t.calendar.as_ref()) {
        if cal_cfg.enabled.unwrap_or(false) && !cal_cfg.accounts.is_empty() {
            tools::calendar::spawn_calendar_reminder_worker(memory.clone(), transports.clone());
        }
    }

    // --- Start Jellyseerr availability poller (only if [tools.jellyseerr] enabled) ---
    // Watches in-flight requests and announces in the requester's room once the
    // download lands on Jellyfin (status → Available).
    if let Some(js) = cfg.tools.as_ref().and_then(|t| t.jellyseerr.as_ref()) {
        if js.enabled.unwrap_or(false) {
            tools::media_request::spawn_media_request_poller(
                js.base_url.clone(),
                js.api_key.clone(),
                media_state.clone(),
                transports.clone(),
                js.announce_channel.clone(),
                js.poll_secs.unwrap_or(180),
            );
        }
    }

    // --- Start Lidarr completion poller (only if [tools.lidarr] enabled) ---
    // Watches in-flight music requests and announces in the requester's room
    // once Lidarr reports every track downloaded (lands on Jellyfin).
    if let Some(la) = cfg.tools.as_ref().and_then(|t| t.lidarr.as_ref()) {
        let lidarr_key = la
            .api_key
            .clone()
            .or_else(|| std::env::var("LIDARR_API_KEY").ok());
        if let (true, Some(api_key)) = (la.enabled.unwrap_or(false), lidarr_key) {
            tools::music_request::spawn_music_request_poller(
                la.base_url.clone(),
                api_key,
                music_req_state.clone(),
                transports.clone(),
                la.announce_channel.clone(),
                la.poll_secs.unwrap_or(180),
            );
        }
    }

    // --- Start radio-host (DJ) worker (only if [tools.dj] enabled + TTS ready) ---
    // Needs the duck-capable TtsRouter to announce over music; without it there's
    // no way to speak the intros, so it stays dormant.
    if let Some(djs) = dj_state.clone() {
        match (tts_router.clone(), cfg.tools.as_ref()) {
            (Some(tts), Some(tcfg)) => match (tcfg.ha_url.clone(), tcfg.ha_token.clone()) {
                (Some(url), Some(tok)) => {
                    dj::spawn_dj_worker(
                        djs,
                        llm.clone(),
                        tts,
                        url,
                        tok,
                        tcfg.searxng_url.clone(),
                        tcfg.dj.clone().unwrap_or_default(),
                    );
                }
                _ => tracing::warn!("[dj] enabled but HA url/token missing — worker not started"),
            },
            _ => tracing::warn!("[dj] enabled but TtsRouter unavailable — worker not started"),
        }
    }

    // --- Pass memory and tool names to TUI transport ---
    if let Some(t) = &tui_transport {
        t.set_memory(memory.clone()).await;
        t.set_tool_names(all_tool_names).await;
        t.set_llm_url(llm_config.api_url.clone()).await;
    }

    // --- Start TUI AFTER all initialization succeeds ---
    if tui_mode {
        // Install panic hook to restore terminal on crash
        let default_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let _ = crossterm::terminal::disable_raw_mode();
            let _ = crossterm::execute!(std::io::stdout(), crossterm::terminal::LeaveAlternateScreen);
            default_hook(info);
        }));
    }

    if let Some(t) = tui_transport {
        let tx_tui = tx.clone();
        tokio::spawn(async move {
            if let Err(e) = t.run(tx_tui).await {
                tracing::error!("TUI transport error: {e:?}");
            }
        });
    }

    // Drop the original sender so rx closes when all transport tasks end.
    drop(tx);

    // --- Audio companion (optional) ---
    let audio_companion = audio_companion::AudioCompanion::from_config(cfg.audio_companion.as_ref())
        .map(Arc::new);
    if audio_companion.is_some() {
        tracing::info!("Audio companion enabled");
    }

    // --- Run bot core ---
    let bot = Arc::new(bot::BotCore::new(llm, classifier_llm, fast_llm, memory, tool_registry, media_queue, job_queue, transports, &data_dir, transcribe_helper, user_registry, device_registry, context_provider, ephemeral_sessions, auth_events, audio_companion, ha_allowed_users));
    bot.run(rx).await;

    Ok(())
}
