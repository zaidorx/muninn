use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use async_trait::async_trait;
use futures_util::StreamExt;
use matrix_sdk::{
    attachment::AttachmentConfig,
    config::SyncSettings,
    encryption::verification::{
        SasState, SasVerification, Verification, VerificationRequest, VerificationRequestState,
    },
    room::Room,
    ruma::{
        api::client::uiaa,
        events::{
            key::verification::request::ToDeviceKeyVerificationRequestEvent,
            reaction::ReactionEventContent,
            relation::{Annotation, Thread},
            room::{
                member::StrippedRoomMemberEvent,
                message::{
                    MessageType, OriginalSyncRoomMessageEvent, Relation,
                    RoomMessageEventContent,
                },
            },
        },
        OwnedDeviceId, OwnedEventId, OwnedRoomId, OwnedUserId, UserId,
    },
    Client, SessionMeta,
};
use tokio::sync::{mpsc, OnceCell};
use tracing::{error, info, warn};

use crate::config::MatrixConfig;
use super::{FileAttachment, IncomingMessage};

#[derive(serde::Serialize, serde::Deserialize)]
struct StoredSession {
    device_id: String,
    access_token: String,
}

pub struct MatrixTransport {
    config: MatrixConfig,
    client: OnceCell<Client>,
    session_file: String,
}

impl MatrixTransport {
    pub fn new(config: MatrixConfig, data_dir: &str) -> Self {
        let session_file = format!("{data_dir}/session.json");
        Self {
            config,
            client: OnceCell::new(),
            session_file,
        }
    }
}

#[async_trait]
impl super::Transport for MatrixTransport {
    fn id(&self) -> &str {
        "matrix"
    }

    async fn run(&self, tx: mpsc::Sender<IncomingMessage>) -> Result<()> {
        let user_id: OwnedUserId = self.config.user_id
            .parse()
            .context("Invalid Matrix user ID")?;

        let store_path = self.config.store_path
            .clone()
            .unwrap_or_else(|| PathBuf::from("./data/matrix-store"));

        let sync_timeout_secs = self.config.sync_timeout.unwrap_or(10);

        let allowed_users: Option<HashSet<OwnedUserId>> =
            self.config.allowed_users.as_ref().map(|users| {
                users.iter().filter_map(|u| u.parse().ok()).collect()
            });

        std::fs::create_dir_all(&store_path)?;
        if let Some(parent) = std::path::Path::new(&self.session_file).parent() {
            std::fs::create_dir_all(parent)?;
        }

        let client = build_and_login(
            &self.config.homeserver,
            &user_id,
            &self.config.password,
            &store_path,
            &self.session_file,
        )
        .await?;

        // Store client for send_message()
        self.client.set(client.clone()).ok();

        info!("Logged in as {}", user_id);

        // --- E2EE setup ---
        setup_e2ee(&client, &user_id, &self.config.password).await;

        // Prune leftover own-device sessions from past logins so they don't
        // accumulate and trip Element's "has not verified all sessions"
        // warning (every uncross-signed leftover device counts). Recency-gated:
        // only sessions idle beyond `prune_keep_active_days` are deleted, so a
        // second legitimate client sharing this account (the cron-scripts token)
        // is NOT killed on boot. See prune_stale_devices.
        prune_stale_devices(
            &client,
            &user_id,
            &self.config.password,
            self.config.prune_keep_active_days.unwrap_or(30),
        )
        .await;

        // Auto-accept SAS verification from allowlisted users + our own user
        // (cross-signing self-verification). Registered before initial sync so
        // an in-flight pending request still gets picked up.
        setup_verification_handler(&client, &self.config, &user_id);

        // Initial sync to consume old messages before registering handler.
        info!("Running initial sync...");
        let sync_settings = SyncSettings::default()
            .timeout(std::time::Duration::from_secs(sync_timeout_secs));
        let response = client
            .sync_once(sync_settings.clone())
            .await
            .context("Initial sync failed")?;
        info!(
            "Initial sync complete — {} rooms joined",
            response.rooms.joined.len()
        );

        let mut sync_token = response.next_batch;

        // --- Event handlers ---
        let bot_user_id = user_id.clone();
        let allowed_users = std::sync::Arc::new(allowed_users);

        // Auto-accept invites from allowed users
        let invite_allowed = allowed_users.clone();
        let invite_bot_id = bot_user_id.clone();
        client.add_event_handler(move |event: StrippedRoomMemberEvent, room: Room| {
            let allowed = invite_allowed.clone();
            let bot_id = invite_bot_id.clone();
            async move {
                // Only handle invites for us
                if event.state_key != bot_id {
                    return;
                }

                let inviter = &event.sender;

                // Check if inviter is allowed
                let is_allowed = match *allowed {
                    Some(ref users) => users.contains(inviter),
                    None => true, // No whitelist = accept all
                };

                if is_allowed {
                    info!("Accepting invite from {inviter} to {}", room.room_id());
                    if let Err(e) = room.join().await {
                        error!("Failed to join room {}: {e}", room.room_id());
                    }
                } else {
                    info!("Ignoring invite from {inviter} (not in allowed_users)");
                }
            }
        });

        // Drain invites that were ALREADY pending at startup. The handler above
        // only fires for invites that arrive during the live sync loop — an
        // invite delivered in the initial sync (or received while Muninn was
        // offline / its sync was wedged) is consumed before any handler exists
        // and would otherwise sit unaccepted forever. This bit us after the
        // Synapse storage migration: two invites (a new DM, a shared room) were
        // stranded silently. Mirrors the handler's allowlist.
        for room in client.invited_rooms() {
            let inviter = match room.invite_details().await {
                Ok(details) => details.inviter_id,
                Err(e) => {
                    warn!(
                        "Pending invite to {}: can't read inviter ({e}); skipping",
                        room.room_id()
                    );
                    continue;
                }
            };
            let is_allowed = match *allowed_users {
                Some(ref users) => users.contains(&inviter),
                None => true, // no allowlist = accept all
            };
            if is_allowed {
                info!("Accepting pending invite from {inviter} to {}", room.room_id());
                if let Err(e) = room.join().await {
                    error!("Failed to join pending-invite room {}: {e}", room.room_id());
                }
            } else {
                info!("Ignoring pending invite from {inviter} (not in allowed_users)");
            }
        }

        // Message handler: forward messages from allowed users
        let handler_client = client.clone();
        client.add_event_handler(move |event: OriginalSyncRoomMessageEvent, room: Room| {
            let tx = tx.clone();
            let bot_user_id = bot_user_id.clone();
            let allowed_users = allowed_users.clone();
            let client = handler_client.clone();
            async move {
                if event.sender == bot_user_id {
                    return;
                }

                // Check allowed users
                if let Some(ref allowed) = *allowed_users {
                    if !allowed.contains(&event.sender) {
                        return;
                    }
                }

                let (body, image_data, audio_data, file_data) = match &event.content.msgtype {
                    MessageType::Text(text) => {
                        let body = text.body.trim();
                        if body.is_empty() {
                            return;
                        }
                        (body.to_string(), None, None, None)
                    }
                    MessageType::Image(image) => {
                        // Download image bytes via Matrix media API
                        let data = match client.media().get_file(image, false).await {
                            Ok(Some(bytes)) => bytes,
                            Ok(None) => {
                                warn!("Image message had no downloadable content");
                                return;
                            }
                            Err(e) => {
                                error!("Failed to download image from Matrix: {e}");
                                return;
                            }
                        };
                        info!("Downloaded image from Matrix: {} ({} bytes)", image.body, data.len());
                        let caption = image.body.trim().to_string();
                        (caption, Some(data), None, None)
                    }
                    MessageType::Audio(audio) => {
                        let data = match client.media().get_file(audio, false).await {
                            Ok(Some(bytes)) => bytes,
                            Ok(None) => {
                                warn!("Audio message had no downloadable content");
                                return;
                            }
                            Err(e) => {
                                error!("Failed to download audio from Matrix: {e}");
                                return;
                            }
                        };
                        info!("Downloaded audio from Matrix: {} ({} bytes)", audio.body, data.len());
                        let caption = audio.body.trim().to_string();
                        (caption, None, Some(data), None)
                    }
                    MessageType::File(file) => {
                        let data = match client.media().get_file(file, false).await {
                            Ok(Some(bytes)) => bytes,
                            Ok(None) => {
                                warn!("File message had no downloadable content");
                                return;
                            }
                            Err(e) => {
                                error!("Failed to download file from Matrix: {e}");
                                return;
                            }
                        };
                        let mime = file.info.as_ref().and_then(|i| i.mimetype.clone());
                        info!("Downloaded file from Matrix: {} ({} bytes, mime={:?})",
                            file.body, data.len(), mime);
                        let caption = file.body.trim().to_string();
                        let attachment = FileAttachment {
                            bytes: data,
                            filename: file.body.clone(),
                            mime_type: mime,
                            kind_hint: "file".to_string(),
                        };
                        (caption, None, None, Some(attachment))
                    }
                    MessageType::Video(video) => {
                        let data = match client.media().get_file(video, false).await {
                            Ok(Some(bytes)) => bytes,
                            Ok(None) => {
                                warn!("Video message had no downloadable content");
                                return;
                            }
                            Err(e) => {
                                error!("Failed to download video from Matrix: {e}");
                                return;
                            }
                        };
                        let mime = video.info.as_ref().and_then(|i| i.mimetype.clone());
                        info!("Downloaded video from Matrix: {} ({} bytes, mime={:?})",
                            video.body, data.len(), mime);
                        let caption = video.body.trim().to_string();
                        let attachment = FileAttachment {
                            bytes: data,
                            filename: video.body.clone(),
                            mime_type: mime,
                            kind_hint: "video".to_string(),
                        };
                        (caption, None, None, Some(attachment))
                    }
                    _ => return,
                };

                // Detect Matrix threading: if this event has m.relates_to.m.thread,
                // lift the thread root event id so the bot can route the reply to the
                // matching topic without re-classifying.
                let thread_root_event_id = match &event.content.relates_to {
                    Some(Relation::Thread(t)) => Some(t.event_id.to_string()),
                    _ => None,
                };

                let msg = IncomingMessage {
                    transport: "matrix".to_string(),
                    channel_id: room.room_id().to_string(),
                    sender: event.sender.to_string(),
                    body,
                    event_id: Some(event.event_id.to_string()),
                    image_data,
                    audio_data,
                    file_data,
                    thread_root_event_id,
                    system_prompt_addendum: None,
                    persona: None,
                };

                if let Err(e) = tx.send(msg).await {
                    error!("Failed to forward message to bot core: {e}");
                }
            }
        });

        // --- Resilient sync loop ---
        info!("Matrix sync loop started (timeout: {sync_timeout_secs}s)");
        loop {
            let settings = sync_settings.clone().token(sync_token.clone());
            match client.sync_once(settings).await {
                Ok(response) => {
                    sync_token = response.next_batch;
                }
                Err(e) => {
                    warn!("Sync error (retrying in 5s): {e}");
                    tokio::time::sleep(std::time::Duration::from_secs(5)).await;
                }
            }
        }
    }

    async fn send_message(
        &self,
        channel_id: &str,
        text: &str,
        thread_root: Option<&str>,
    ) -> Result<String> {
        let client = self.client.get()
            .context("Matrix client not initialized yet")?;

        let room_id: OwnedRoomId = channel_id
            .parse()
            .context("Invalid room ID")?;

        let room = client
            .get_room(&room_id)
            .context("Room not found")?;

        let mut content = markdown_message(text);
        attach_thread_relation(&mut content, thread_root)?;
        let response = room.send(content).await.context("Failed to send message")?;
        Ok(response.response.event_id.to_string())
    }

    async fn send_notice(
        &self,
        channel_id: &str,
        text: &str,
        thread_root: Option<&str>,
    ) -> Result<String> {
        let client = self.client.get()
            .context("Matrix client not initialized yet")?;

        let room_id: OwnedRoomId = channel_id
            .parse()
            .context("Invalid room ID")?;

        let room = client
            .get_room(&room_id)
            .context("Room not found")?;

        let mut content = RoomMessageEventContent::notice_plain(text);
        attach_thread_relation(&mut content, thread_root)?;
        let response = room.send(content).await.context("Failed to send notice")?;
        Ok(response.response.event_id.to_string())
    }

    async fn edit_message(&self, channel_id: &str, event_id: &str, new_text: &str) -> Result<()> {
        let client = self.client.get()
            .context("Matrix client not initialized yet")?;

        let room_id: OwnedRoomId = channel_id.parse().context("Invalid room ID")?;
        let target_id: OwnedEventId = event_id.parse().context("Invalid event ID")?;

        let room = client.get_room(&room_id).context("Room not found")?;

        let metadata = matrix_sdk::ruma::events::room::message::ReplacementMetadata::new(target_id, None);
        let replacement = markdown_message(new_text)
            .make_replacement(metadata);
        room.send(replacement).await.context("Failed to edit message")?;
        Ok(())
    }

    async fn set_typing(&self, channel_id: &str, typing: bool) -> Result<()> {
        let client = self.client.get()
            .context("Matrix client not initialized yet")?;

        let room_id: OwnedRoomId = channel_id
            .parse()
            .context("Invalid room ID")?;

        let room = client
            .get_room(&room_id)
            .context("Room not found")?;

        room.typing_notice(typing).await.context("Failed to set typing indicator")?;
        Ok(())
    }

    async fn react(&self, channel_id: &str, event_id: &str, emoji: &str) -> Result<String> {
        let client = self.client.get()
            .context("Matrix client not initialized yet")?;

        let room_id: OwnedRoomId = channel_id.parse().context("Invalid room ID")?;
        let target_event: OwnedEventId = event_id.parse().context("Invalid event ID")?;

        let room = client.get_room(&room_id).context("Room not found")?;

        let annotation = Annotation::new(target_event, emoji.to_string());
        let content = ReactionEventContent::new(annotation);
        let response = room.send(content).await.context("Failed to send reaction")?;

        Ok(response.response.event_id.to_string())
    }

    async fn remove_reaction(&self, channel_id: &str, reaction_event_id: &str) -> Result<()> {
        let client = self.client.get()
            .context("Matrix client not initialized yet")?;

        let room_id: OwnedRoomId = channel_id.parse().context("Invalid room ID")?;
        let reaction_id: OwnedEventId = reaction_event_id.parse().context("Invalid reaction event ID")?;

        let room = client.get_room(&room_id).context("Room not found")?;

        room.redact(&reaction_id, None, None).await.context("Failed to redact reaction")?;
        Ok(())
    }

    async fn redact(&self, channel_id: &str, event_id: &str) -> Result<()> {
        let client = self.client.get()
            .context("Matrix client not initialized yet")?;

        let room_id: OwnedRoomId = channel_id.parse().context("Invalid room ID")?;
        let target_id: OwnedEventId = event_id.parse().context("Invalid event ID")?;

        let room = client.get_room(&room_id).context("Room not found")?;
        room.redact(&target_id, None, None).await.context("Failed to redact message")?;
        Ok(())
    }

    async fn send_image(
        &self,
        channel_id: &str,
        filename: &str,
        data: Vec<u8>,
        mime_type: &str,
        thread_root: Option<&str>,
    ) -> Result<String> {
        let client = self.client.get()
            .context("Matrix client not initialized yet")?;

        let room_id: OwnedRoomId = channel_id.parse().context("Invalid room ID")?;
        let room = client.get_room(&room_id).context("Room not found")?;

        let content_type: mime::Mime = mime_type.parse().unwrap_or(mime::IMAGE_PNG);

        // Known limitation (matrix-sdk 0.9): AttachmentConfig has no thread relation
        // hook, and replicating the upload+send pipeline manually is out of scope here.
        // Images currently land at the room root even when `thread_root` is set;
        // BotCore follows the image with a text breadcrumb posted in-thread so the
        // reply chain stays coherent. Revisit when matrix-sdk exposes a thread API
        // for attachments.
        if thread_root.is_some() {
            tracing::debug!(
                "send_image: ignoring thread_root (matrix-sdk 0.9 attachment limitation); \
                 falling back to room-root delivery"
            );
        }

        let response = room
            .send_attachment(filename, &content_type, data, AttachmentConfig::new())
            .await
            .context("Failed to send image attachment")?;

        Ok(response.event_id.to_string())
    }

    async fn send_audio(
        &self,
        channel_id: &str,
        filename: &str,
        data: Vec<u8>,
        mime_type: &str,
        thread_root: Option<&str>,
    ) -> Result<Option<String>> {
        let client = self.client.get()
            .context("Matrix client not initialized yet")?;
        let room_id: OwnedRoomId = channel_id.parse().context("Invalid room ID")?;
        let room = client.get_room(&room_id).context("Room not found")?;

        let content_type: mime::Mime = mime_type
            .parse()
            .unwrap_or_else(|_| "audio/mpeg".parse().expect("audio/mpeg is a valid mime"));

        // Same matrix-sdk 0.9 limitation as send_image: AttachmentConfig has
        // no thread relation hook. Audio companion follows a text reply that
        // is itself threaded, so the audio landing at room root is a known
        // trade-off, not a bug.
        if thread_root.is_some() {
            tracing::debug!(
                "send_audio: ignoring thread_root (matrix-sdk 0.9 attachment limitation)"
            );
        }

        let response = room
            .send_attachment(filename, &content_type, data, AttachmentConfig::new())
            .await
            .context("Failed to send audio attachment")?;

        Ok(Some(response.event_id.to_string()))
    }
}

/// Attach an `m.thread` relation to a message-content event. No-op when
/// `thread_root` is None. `Thread::plain` sets `in_reply_to` to the thread root
/// as the reply fallback, which is what non-thread-aware clients (gomuks, older
/// Cinny) render against.
fn attach_thread_relation(
    content: &mut RoomMessageEventContent,
    thread_root: Option<&str>,
) -> Result<()> {
    let Some(root) = thread_root else { return Ok(()) };
    let event_id: OwnedEventId = root.parse().context("Invalid thread root event id")?;
    content.relates_to = Some(Relation::Thread(Thread::plain(event_id.clone(), event_id)));
    Ok(())
}

/// Convert markdown text to a Matrix message with HTML formatted_body.
/// If the text has no markdown formatting, sends as plain text only (saves bytes).
fn markdown_message(text: &str) -> RoomMessageEventContent {
    use pulldown_cmark::{Options, Parser, html};

    let parser = Parser::new_ext(text, Options::ENABLE_STRIKETHROUGH);
    let mut html_output = String::new();
    html::push_html(&mut html_output, parser);

    // Trim trailing newline that pulldown-cmark adds
    let html_trimmed = html_output.trim_end();

    // If the HTML is just <p>plain text</p> with no formatting, send plain
    let stripped = html_trimmed
        .strip_prefix("<p>")
        .and_then(|s| s.strip_suffix("</p>"));
    if let Some(inner) = stripped {
        if !inner.contains('<') {
            return RoomMessageEventContent::text_plain(text);
        }
    }

    RoomMessageEventContent::text_html(text, html_trimmed)
}

/// Build client and authenticate (restore session or fresh login).
async fn build_and_login(
    homeserver: &str,
    user_id: &OwnedUserId,
    password: &str,
    store_path: &PathBuf,
    session_file: &str,
) -> Result<Client> {
    let client = Client::builder()
        .homeserver_url(homeserver)
        .sqlite_store(store_path, None)
        .build()
        .await
        .context("Failed to build Matrix client")?;

    if let Err(e) = try_restore_session(&client, user_id, password, session_file).await {
        warn!("Session restore failed, logging in fresh: {e}");
        drop(client);
        if store_path.exists() {
            std::fs::remove_dir_all(store_path)?;
            std::fs::create_dir_all(store_path)?;
        }
        let _ = std::fs::remove_file(session_file);

        let client = Client::builder()
            .homeserver_url(homeserver)
            .sqlite_store(store_path, None)
            .build()
            .await
            .context("Failed to rebuild Matrix client")?;

        fresh_login(&client, user_id, password, session_file).await?;
        return Ok(client);
    }

    Ok(client)
}

async fn try_restore_session(
    client: &Client,
    user_id: &OwnedUserId,
    password: &str,
    session_file: &str,
) -> Result<()> {
    let session_data = std::fs::read_to_string(session_file);
    match session_data {
        Ok(data) => {
            let stored: StoredSession =
                serde_json::from_str(&data).context("Failed to parse session file")?;

            let session = matrix_sdk::AuthSession::Matrix(
                matrix_sdk::authentication::matrix::MatrixSession {
                    meta: SessionMeta {
                        user_id: user_id.clone(),
                        device_id: stored.device_id.as_str().into(),
                    },
                    tokens: matrix_sdk::SessionTokens {
                        access_token: stored.access_token,
                        refresh_token: None,
                    },
                },
            );

            client
                .restore_session(session)
                .await
                .context("Failed to restore session")?;
            info!("Session restored (device: {})", stored.device_id);
            Ok(())
        }
        Err(_) => fresh_login(client, user_id, password, session_file).await,
    }
}

async fn fresh_login(client: &Client, user_id: &OwnedUserId, password: &str, session_file: &str) -> Result<()> {
    let response = client
        .matrix_auth()
        .login_username(user_id.localpart(), password)
        .initial_device_display_name("Muninn")
        .send()
        .await
        .context("Matrix login failed")?;

    let stored = StoredSession {
        device_id: response.device_id.to_string(),
        access_token: response.access_token.clone(),
    };
    let json = serde_json::to_string_pretty(&stored)?;
    std::fs::write(session_file, json)?;

    info!("Fresh login successful (device: {})", response.device_id);
    Ok(())
}

async fn setup_e2ee(client: &Client, user_id: &OwnedUserId, password: &str) {
    let encryption = client.encryption();

    info!("Waiting for E2EE initialization...");
    encryption.wait_for_e2ee_initialization_tasks().await;

    match encryption.bootstrap_cross_signing(None).await {
        Ok(()) => info!("Cross-signing bootstrapped (no UIA required)"),
        Err(e) => {
            if let Some(uiaa_info) = e.as_uiaa_response() {
                info!("UIA required for cross-signing, retrying with password auth...");
                let mut pw = uiaa::Password::new(
                    uiaa::UserIdentifier::from(uiaa::MatrixUserIdentifier::new(
                        user_id.localpart().to_owned(),
                    )),
                    password.to_owned(),
                );
                pw.session = uiaa_info.session.clone();

                match encryption
                    .bootstrap_cross_signing(Some(uiaa::AuthData::Password(pw)))
                    .await
                {
                    Ok(()) => info!("Cross-signing bootstrapped (UIA satisfied)"),
                    Err(e2) => warn!("Cross-signing bootstrap failed after UIA: {e2}"),
                }
            } else {
                warn!("Cross-signing bootstrap failed (non-UIA error): {e}");
            }
        }
    }

    if let Some(device_id) = client.device_id() {
        info!("Device ID: {device_id}");
    }
    match encryption.cross_signing_status().await {
        Some(status) => info!("Cross-signing status: {status:?}"),
        None => warn!("Cross-signing status unavailable"),
    }
}

/// Delete every own-device session except the one we're running on.
///
/// Muninn mints a brand-new device on each fresh login (matrix-sdk binds a
/// crypto store to a single device, so the store is wiped + a new device
/// created whenever session restore fails). Those old sessions linger on the
/// homeserver forever, and because none of them are cross-signed Element shows
/// "Muninn has not verified all of their sessions" in any E2EE room — so we
/// prune leftovers on boot.
///
/// But this account is NOT strictly single-instance: the repo's cron scripts
/// (`scripts/matrix/matrix-send.py` etc.) post as the same `@kai` user with
/// their own long-lived token. Blindly deleting every non-current device nukes
/// that token (→ `MATRIX_TOKEN` 401, silent loss of morning-weather/health/
/// watchdog posts). So prune only devices idle beyond `keep_active_days`:
/// a session used within the window is a live client we must keep; a never-seen
/// or long-idle one is a dead leftover. Best-effort — any failure is logged and
/// swallowed (never block startup on housekeeping).
async fn prune_stale_devices(
    client: &Client,
    user_id: &OwnedUserId,
    password: &str,
    keep_active_days: u64,
) {
    let Some(current) = client.device_id().map(|d| d.to_owned()) else {
        warn!("Device prune skipped: current device_id unknown");
        return;
    };

    let now_ms: u64 = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let keep_window_ms = keep_active_days.saturating_mul(24 * 60 * 60 * 1000);

    let stale: Vec<OwnedDeviceId> = match client.devices().await {
        Ok(resp) => resp
            .devices
            .into_iter()
            .filter(|d| d.device_id != current)
            // Keep any session seen within the active window — that's a live
            // co-client (e.g. the cron-scripts token), not a dead leftover.
            // Never-seen (None) or long-idle devices are provably dead.
            .filter(|d| match d.last_seen_ts {
                Some(ts) => {
                    let seen_ms: u64 = ts.get().into();
                    now_ms.saturating_sub(seen_ms) > keep_window_ms
                }
                None => true,
            })
            .map(|d| d.device_id)
            .collect(),
        Err(e) => {
            warn!("Device prune skipped: failed to list devices: {e}");
            return;
        }
    };

    if stale.is_empty() {
        info!(
            "Device prune: nothing to delete (current {current} + sessions active within {keep_active_days}d kept)"
        );
        return;
    }
    info!(
        "Device prune: deleting {} session(s) idle >{keep_active_days}d, keeping {current} + active co-clients",
        stale.len()
    );

    // delete_devices always 401s first with a UIA challenge; retry with password.
    match client.delete_devices(&stale, None).await {
        Ok(_) => info!("Device prune: deleted {} session(s) (no UIA)", stale.len()),
        Err(e) => {
            if let Some(uiaa_info) = e.as_uiaa_response() {
                let mut pw = uiaa::Password::new(
                    uiaa::UserIdentifier::from(uiaa::MatrixUserIdentifier::new(
                        user_id.localpart().to_owned(),
                    )),
                    password.to_owned(),
                );
                pw.session = uiaa_info.session.clone();
                match client
                    .delete_devices(&stale, Some(uiaa::AuthData::Password(pw)))
                    .await
                {
                    Ok(_) => info!("Device prune: deleted {} stale session(s)", stale.len()),
                    Err(e2) => warn!("Device prune failed after UIA: {e2}"),
                }
            } else {
                warn!("Device prune failed (non-UIA error): {e}");
            }
        }
    }
}

// ─── SAS verification auto-accept ────────────────────────────────────────────
//
// Element's "Verify User" button sends an `m.key.verification.request` and
// then expects the other side to drive the SAS (emoji) flow to completion.
// We can't read emojis from a headless bot, so we trust-on-first-use: any
// request from a user in `allowed_users` (the same allowlist that already
// gates conversation) or from our own mxid is auto-accepted and auto-confirmed
// without comparing emojis. The threat model assumes the owner's account is not
// compromised; if it were, verification fraud is the least of the problems.

fn setup_verification_handler(client: &Client, config: &MatrixConfig, own_user: &UserId) {
    let mut allowlist: HashSet<OwnedUserId> = HashSet::new();
    allowlist.insert(own_user.to_owned());
    if let Some(users) = &config.allowed_users {
        for u in users {
            match OwnedUserId::try_from(u.as_str()) {
                Ok(id) => {
                    allowlist.insert(id);
                }
                Err(e) => warn!("Skipping malformed mxid in allowed_users: {u} ({e})"),
            }
        }
    }
    let allowlist = Arc::new(allowlist);
    info!(
        "Verification auto-accept armed for {} user(s)",
        allowlist.len()
    );

    // Path 1: to-device verification requests (e.g. cross-signing flows).
    //
    // CRITICAL: the verification drive loop awaits on `request.changes()` and
    // `sas.changes()` streams which only resolve as the protocol progresses
    // (seconds to minutes). matrix-sdk awaits event handler futures serially
    // before dispatching the next event — running the drive loop inline wedges
    // the entire event dispatcher (no more inbound messages, verification
    // included). Detach via tokio::spawn so the handler returns immediately.
    {
        let allowlist = allowlist.clone();
        client.add_event_handler(
            move |ev: ToDeviceKeyVerificationRequestEvent, client: Client| {
                let allowlist = allowlist.clone();
                async move {
                    if !allowlist.contains(&ev.sender) {
                        info!(
                            "Ignoring to-device verification request from non-allowlisted user {}",
                            ev.sender
                        );
                        return;
                    }
                    let sender = ev.sender.clone();
                    let transaction_id = ev.content.transaction_id.clone();
                    tokio::spawn(async move {
                        let req = client
                            .encryption()
                            .get_verification_request(&sender, &transaction_id)
                            .await;
                        if let Some(req) = req {
                            info!("Auto-accepting to-device verification from {sender}");
                            accept_and_drive(req).await;
                        } else {
                            warn!(
                                "Got to-device verification request from {sender} but SDK had no matching object"
                            );
                        }
                    });
                }
            },
        );
    }

    // Path 2: in-room verification requests (Element's "Verify User" from a DM).
    {
        let allowlist = allowlist.clone();
        client.add_event_handler(
            move |ev: OriginalSyncRoomMessageEvent, room: Room, client: Client| {
                let allowlist = allowlist.clone();
                async move {
                    if !matches!(ev.content.msgtype, MessageType::VerificationRequest(_)) {
                        return;
                    }
                    if !allowlist.contains(&ev.sender) {
                        info!(
                            "Ignoring in-room verification request from non-allowlisted user {}",
                            ev.sender
                        );
                        return;
                    }
                    let sender = ev.sender.clone();
                    let event_id = ev.event_id.clone();
                    let room_id = room.room_id().to_owned();
                    tokio::spawn(async move {
                        let req = client
                            .encryption()
                            .get_verification_request(&sender, event_id.as_str())
                            .await;
                        if let Some(req) = req {
                            info!(
                                "Auto-accepting in-room verification from {sender} in {room_id}"
                            );
                            accept_and_drive(req).await;
                        } else {
                            warn!(
                                "Got in-room verification request from {sender} but SDK had no matching object"
                            );
                        }
                    });
                }
            },
        );
    }
}

async fn accept_and_drive(request: VerificationRequest) {
    // Subscribe BEFORE accepting — changes() is a future-only stream, so any
    // state transition triggered by accept() must be observable after subscribe.
    let mut stream = request.changes();
    if let Err(e) = request.accept().await {
        warn!("Failed to accept verification request: {e}");
        return;
    }
    // If Element pre-started SAS in the same flow, state may already be past
    // Ready by the time we get here. Process current state once.
    if let Some(sas) = sas_from_state(&request.state()) {
        info!("Verification already at SAS on entry — driving");
        drive_sas(sas).await;
        return;
    }
    while let Some(state) = stream.next().await {
        info!("Verification state: {}", state_label(&state));
        match state {
            VerificationRequestState::Ready { .. } => {
                // Element accepted the request but won't always auto-start
                // SAS on its own — drive it from here so we don't wait on a
                // human click.
                match request.start_sas().await {
                    Ok(Some(sas)) => {
                        info!("Started SAS as initiator");
                        drive_sas(sas).await;
                        break;
                    }
                    Ok(None) => {
                        info!("start_sas() returned None — waiting for the other side");
                    }
                    Err(e) => {
                        warn!("Failed to start SAS: {e}");
                        let _ = request.cancel().await;
                        break;
                    }
                }
            }
            VerificationRequestState::Transitioned { verification, .. } => {
                if let Verification::SasV1(sas) = verification {
                    drive_sas(sas).await;
                    break;
                }
                warn!("Non-SAS verification flow — cancelling");
                let _ = request.cancel().await;
                break;
            }
            VerificationRequestState::Done | VerificationRequestState::Cancelled(_) => break,
            _ => {}
        }
    }
}

fn sas_from_state(state: &VerificationRequestState) -> Option<SasVerification> {
    if let VerificationRequestState::Transitioned {
        verification: Verification::SasV1(sas),
        ..
    } = state
    {
        Some(sas.clone())
    } else {
        None
    }
}

fn state_label(state: &VerificationRequestState) -> &'static str {
    match state {
        VerificationRequestState::Created { .. } => "Created",
        VerificationRequestState::Requested { .. } => "Requested",
        VerificationRequestState::Ready { .. } => "Ready",
        VerificationRequestState::Transitioned { .. } => "Transitioned",
        VerificationRequestState::Done => "Done",
        VerificationRequestState::Cancelled(_) => "Cancelled",
    }
}

async fn drive_sas(sas: SasVerification) {
    let mut stream = sas.changes();
    // Only call accept() when the *other* side initiated SAS. If we initiated
    // (via VerificationRequest::start_sas), there's nothing to accept on our
    // end — we just wait for the protocol to reach KeysExchanged.
    if !sas.we_started() {
        if let Err(e) = sas.accept().await {
            warn!("Failed to accept SAS: {e}");
            let _ = sas.cancel().await;
            return;
        }
    }
    // Race fix: handle current state once before draining the stream.
    if process_sas_state(&sas.state(), &sas).await {
        return;
    }
    while let Some(state) = stream.next().await {
        if process_sas_state(&state, &sas).await {
            return;
        }
    }
}

/// Returns true if the flow is terminal (done or cancelled) and the caller
/// should stop. Confirms on KeysExchanged.
async fn process_sas_state(state: &SasState, sas: &SasVerification) -> bool {
    match state {
        SasState::KeysExchanged { emojis, decimals } => {
            if let Some(short) = emojis {
                let symbols: Vec<&str> = short.emojis.iter().map(|e| e.symbol).collect();
                info!(
                    "SAS emojis (auto-confirming, NOT visually verified): {:?} decimals={:?}",
                    symbols, decimals
                );
            } else {
                info!("SAS keys exchanged, decimals={:?} (auto-confirming)", decimals);
            }
            if let Err(e) = sas.confirm().await {
                warn!("Failed to confirm SAS: {e}");
                let _ = sas.cancel().await;
                return true;
            }
            false
        }
        SasState::Done { .. } => {
            info!("SAS verification complete");
            true
        }
        SasState::Cancelled(info) => {
            warn!("SAS verification cancelled: {info:?}");
            true
        }
        SasState::Created { .. } => {
            info!("SAS state: Created");
            false
        }
        SasState::Started { .. } => {
            info!("SAS state: Started");
            false
        }
        SasState::Accepted { .. } => {
            info!("SAS state: Accepted");
            false
        }
        SasState::Confirmed => {
            info!("SAS state: Confirmed (local), waiting for remote");
            false
        }
    }
}
