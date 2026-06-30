use std::io::{self, Stdout};
use std::sync::Arc;

use anyhow::Result;
use async_trait::async_trait;
use crossterm::{
    event::{self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use ratatui::{
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout, Margin},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{
        Block, Borders, List, ListItem, ListState, Paragraph, Scrollbar,
        ScrollbarOrientation, ScrollbarState, Wrap,
    },
    Frame, Terminal,
};
use tokio::sync::{mpsc, Mutex};

use crate::config::TuiConfig;
use crate::memory::Memory;
use crate::transport::{IncomingMessage, Transport};
use super::tui_resources::{self, ResourceSnapshot, SharedResources};

// ── Events ─────────────────────────────────────────────────────

#[derive(Debug)]
enum TuiEvent {
    BotMessage(String),
    Typing(bool),
    StreamStart,
    StreamDelta(String),
    StreamEnd,
    ToolStart { name: String, args: String },
    ToolEnd { name: String, duration_ms: u64, summary: String },
}

// ── Data model ─────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
enum ToolStatus { Running, Done }

#[derive(Debug, Clone)]
struct ToolExecution {
    name: String,
    args_preview: String,
    started_at: std::time::Instant,
    status: ToolStatus,
    duration_ms: Option<u64>,
    summary: Option<String>,
}

#[derive(Debug, Clone)]
struct ChatMessage {
    db_id: Option<i64>,
    sender: String,
    body: String,
    is_bot: bool,
    timestamp: String,
}

#[derive(Debug, Clone)]
struct Conversation {
    channel_id: String,
    label: String,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum SidebarPanel {
    Conversations,
    Messages,
}

struct SidebarState {
    visible: bool,
    panel: SidebarPanel,
    conversations: Vec<Conversation>,
    selected_conv: usize,
    selected_msg: usize,
    fork_counter: u32,
}

impl SidebarState {
    fn new(base_channel: &str) -> Self {
        Self {
            visible: false,
            panel: SidebarPanel::Messages,
            conversations: vec![Conversation {
                channel_id: base_channel.to_string(),
                label: "main".to_string(),
            }],
            selected_conv: 0,
            selected_msg: 0,
            fork_counter: 0,
        }
    }
}

// ── TUI state ──────────────────────────────────────────────────

struct TuiState {
    messages: Vec<ChatMessage>,
    input: String,
    cursor_pos: usize,
    typing: bool,
    scroll_offset: u16,
    tool_indicators: Vec<String>,
    history: Vec<String>,
    history_index: Option<usize>,
    history_draft: String,
    sidebar: SidebarState,
    active_channel_id: String,
    tool_panel_visible: bool,
    available_tools: Vec<String>,
    tool_executions: Vec<ToolExecution>,
    spinner_tick: usize,
    auto_scroll: bool,
}

impl TuiState {
    fn new(base_channel: &str) -> Self {
        Self {
            messages: Vec::new(),
            input: String::new(),
            cursor_pos: 0,
            typing: false,
            scroll_offset: 0,
            tool_indicators: Vec::new(),
            history: Vec::new(),
            history_index: None,
            history_draft: String::new(),
            sidebar: SidebarState::new(base_channel),
            active_channel_id: base_channel.to_string(),
            tool_panel_visible: false,
            available_tools: Vec::new(),
            tool_executions: Vec::new(),
            spinner_tick: 0,
            auto_scroll: true,
        }
    }

    fn history_back(&mut self) {
        if self.history.is_empty() {
            return;
        }
        match self.history_index {
            None => {
                self.history_draft = self.input.clone();
                let idx = self.history.len() - 1;
                self.history_index = Some(idx);
                self.input = self.history[idx].clone();
            }
            Some(idx) if idx > 0 => {
                let idx = idx - 1;
                self.history_index = Some(idx);
                self.input = self.history[idx].clone();
            }
            _ => return,
        }
        self.cursor_pos = self.input.len();
    }

    fn history_forward(&mut self) {
        match self.history_index {
            Some(idx) if idx + 1 < self.history.len() => {
                let idx = idx + 1;
                self.history_index = Some(idx);
                self.input = self.history[idx].clone();
                self.cursor_pos = self.input.len();
            }
            Some(_) => {
                self.history_index = None;
                self.input = self.history_draft.clone();
                self.cursor_pos = self.input.len();
            }
            None => {}
        }
    }
}

// ── User identity ──────────────────────────────────────────────

#[derive(Debug, Clone)]
struct TuiUser {
    display_name: String,
    sender_id: String,
}

// ── Transport ──────────────────────────────────────────────────

pub struct TuiTransport {
    config: TuiConfig,
    event_tx: mpsc::UnboundedSender<TuiEvent>,
    event_rx: Mutex<Option<mpsc::UnboundedReceiver<TuiEvent>>>,
    state: Arc<Mutex<TuiState>>,
    user: Mutex<Option<TuiUser>>,
    memory: Mutex<Option<Arc<Memory>>>,
    resources: SharedResources,
    llm_api_url: Mutex<Option<String>>,
}

impl TuiTransport {
    pub fn new(config: TuiConfig) -> Self {
        let base_channel = config
            .channel_id
            .clone()
            .unwrap_or_else(|| "tui:local".to_string());
        let (event_tx, event_rx) = mpsc::unbounded_channel();
        let resources = Arc::new(Mutex::new(tui_resources::ResourceSnapshot::default()));
        Self {
            config,
            event_tx,
            event_rx: Mutex::new(Some(event_rx)),
            state: Arc::new(Mutex::new(TuiState::new(&base_channel))),
            user: Mutex::new(None),
            memory: Mutex::new(None),
            resources,
            llm_api_url: Mutex::new(None),
        }
    }

    /// Inject memory system (called from main.rs after Memory is created).
    pub async fn set_memory(&self, memory: Arc<Memory>) {
        *self.memory.lock().await = Some(memory);
    }

    /// Set the LLM API URL for health checking.
    pub async fn set_llm_url(&self, url: String) {
        *self.llm_api_url.lock().await = Some(url);
    }

    /// Set the list of available tool names (called from main.rs after registry is built).
    pub async fn set_tool_names(&self, names: Vec<String>) {
        self.state.lock().await.available_tools = names;
    }

    fn base_channel(&self) -> String {
        self.config
            .channel_id
            .clone()
            .unwrap_or_else(|| "tui:local".to_string())
    }

    fn now_str() -> String {
        chrono::Local::now().format("%H:%M").to_string()
    }

    fn prompt_username(&self) -> TuiUser {
        if let Some(name) = &self.config.user_name {
            return TuiUser {
                display_name: name.clone(),
                sender_id: name.clone(),
            };
        }

        println!();
        println!("  Welcome to Muninn TUI");
        println!();
        println!("  Enter your Matrix username (e.g. @user:matrix.org)");
        println!("  Leave blank for guest access.");
        println!();
        print!("  Username: ");
        let _ = io::Write::flush(&mut io::stdout());

        let mut input = String::new();
        let _ = io::stdin().read_line(&mut input);
        let input = input.trim().to_string();

        if input.is_empty() {
            println!("  Continuing as guest.");
            println!();
            TuiUser {
                display_name: "Guest".to_string(),
                sender_id: "guest".to_string(),
            }
        } else {
            let display = if input.starts_with('@') {
                input[1..].split(':').next().unwrap_or(&input).to_string()
            } else {
                input.clone()
            };
            println!("  Logged in as {display}.");
            println!();
            TuiUser {
                display_name: display,
                sender_id: input,
            }
        }
    }

    /// Load existing forks from DB on startup.
    async fn load_conversations(&self) {
        let mem = self.memory.lock().await;
        let Some(memory) = mem.as_ref() else { return };
        let base = self.base_channel();
        if let Ok(channels) = memory.get_channels_like(&base).await {
            let mut state = self.state.lock().await;
            state.sidebar.conversations.clear();
            let mut counter: u32 = 0;
            for ch in channels {
                let label = if ch == base {
                    "main".to_string()
                } else {
                    let suffix = ch.strip_prefix(&format!("{base}/")).unwrap_or(&ch);
                    counter += 1;
                    suffix.to_string()
                };
                state.sidebar.conversations.push(Conversation {
                    channel_id: ch,
                    label,
                });
            }
            // If base channel wasn't in DB yet (fresh start), ensure "main" exists
            if state.sidebar.conversations.is_empty() {
                state.sidebar.conversations.push(Conversation {
                    channel_id: base,
                    label: "main".to_string(),
                });
            }
            state.sidebar.fork_counter = counter;
        }
    }

    /// Load messages from DB for a given channel, replacing the in-memory messages.
    async fn load_channel_messages(&self, channel_id: &str) {
        let mem = self.memory.lock().await;
        let Some(memory) = mem.as_ref() else { return };
        if let Ok(db_msgs) = memory.get_all_messages(channel_id).await {
            let mut state = self.state.lock().await;
            state.messages = db_msgs
                .into_iter()
                .map(|m| {
                    let is_bot = m.role == "assistant";
                    let ts = m
                        .created_at
                        .get(11..16)
                        .unwrap_or("??:??")
                        .to_string();
                    ChatMessage {
                        db_id: Some(m.id),
                        sender: if is_bot {
                            "Muninn".to_string()
                        } else {
                            m.sender.clone()
                        },
                        body: m.content,
                        is_bot,
                        timestamp: ts,
                    }
                })
                .collect();
            state.auto_scroll = true;
        }
    }
}

#[async_trait]
impl Transport for TuiTransport {
    fn id(&self) -> &str {
        "tui"
    }

    async fn run(&self, tx: mpsc::Sender<IncomingMessage>) -> Result<()> {
        let mut event_rx = self
            .event_rx
            .lock()
            .await
            .take()
            .expect("TUI run() called twice");

        let user = self.prompt_username();
        *self.user.lock().await = Some(user);

        // Start resource monitor (needs LLM URL which is set after new())
        let llm_url = self.llm_api_url.lock().await.clone();
        tui_resources::spawn_monitor(
            self.resources.clone(),
            std::time::Duration::from_secs(2),
            llm_url,
        );

        // Load existing conversations from DB
        self.load_conversations().await;

        enable_raw_mode()?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;
        let backend = CrosstermBackend::new(stdout);
        let mut terminal = Terminal::new(backend)?;

        let result = self.event_loop(&mut terminal, &mut event_rx, &tx).await;

        disable_raw_mode()?;
        execute!(terminal.backend_mut(), LeaveAlternateScreen, DisableMouseCapture)?;
        terminal.show_cursor()?;

        result
    }

    async fn send_message(&self, _channel_id: &str, text: &str, _thread_root: Option<&str>) -> Result<String> {
        let _ = self.event_tx.send(TuiEvent::BotMessage(text.to_string()));
        Ok(String::new())
    }

    async fn edit_message(&self, _channel_id: &str, _event_id: &str, new_text: &str) -> Result<()> {
        // TUI doesn't track event ids; surface the edit as a fresh bot line.
        let _ = self.event_tx.send(TuiEvent::BotMessage(new_text.to_string()));
        Ok(())
    }

    async fn send_notice(&self, _channel_id: &str, text: &str, _thread_root: Option<&str>) -> Result<String> {
        let _ = self.event_tx.send(TuiEvent::BotMessage(text.to_string()));
        Ok(String::new())
    }

    async fn redact(&self, _channel_id: &str, _event_id: &str) -> Result<()> {
        // TUI doesn't render persistent message ids; nothing to redact.
        Ok(())
    }

    async fn set_typing(&self, _channel_id: &str, typing: bool) -> Result<()> {
        let _ = self.event_tx.send(TuiEvent::Typing(typing));
        Ok(())
    }

    async fn react(&self, _channel_id: &str, _event_id: &str, emoji: &str) -> Result<String> {
        let mut state = self.state.lock().await;
        state.tool_indicators.push(emoji.to_string());
        Ok(emoji.to_string())
    }

    async fn remove_reaction(&self, _channel_id: &str, reaction_event_id: &str) -> Result<()> {
        let mut state = self.state.lock().await;
        state.tool_indicators.retain(|e| e != reaction_event_id);
        Ok(())
    }

    async fn send_image(
        &self,
        _channel_id: &str,
        filename: &str,
        data: Vec<u8>,
        _mime_type: &str,
        _thread_root: Option<&str>,
    ) -> Result<String> {
        // Save image to data/images/ and open with system viewer
        let dir = std::path::Path::new("data/images");
        std::fs::create_dir_all(dir)?;
        let path = dir.join(filename);
        std::fs::write(&path, &data)?;
        let abs_path = std::fs::canonicalize(&path)
            .unwrap_or_else(|_| path.clone());

        // Show path in chat
        let msg = format!("**Image saved:** `{}`", abs_path.display());
        let _ = self.event_tx.send(TuiEvent::BotMessage(msg));

        // Open with system viewer (non-blocking, best-effort)
        let _ = std::process::Command::new("xdg-open")
            .arg(&abs_path)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn();

        Ok(abs_path.display().to_string())
    }

    fn supports_streaming(&self) -> bool {
        true
    }

    async fn stream_start(&self, _channel_id: &str) -> Result<()> {
        let _ = self.event_tx.send(TuiEvent::StreamStart);
        Ok(())
    }

    async fn stream_delta(&self, _channel_id: &str, delta: &str) -> Result<()> {
        let _ = self.event_tx.send(TuiEvent::StreamDelta(delta.to_string()));
        Ok(())
    }

    async fn stream_end(&self, _channel_id: &str) -> Result<()> {
        let _ = self.event_tx.send(TuiEvent::StreamEnd);
        Ok(())
    }

    async fn tool_start(&self, _channel_id: &str, name: &str, args: &str) -> Result<()> {
        let _ = self.event_tx.send(TuiEvent::ToolStart {
            name: name.to_string(),
            args: args.to_string(),
        });
        Ok(())
    }

    async fn tool_end(&self, _channel_id: &str, name: &str, duration_ms: u64, summary: &str) -> Result<()> {
        let _ = self.event_tx.send(TuiEvent::ToolEnd {
            name: name.to_string(),
            duration_ms,
            summary: summary.to_string(),
        });
        Ok(())
    }
}

// ── Event loop & key handling ──────────────────────────────────

impl TuiTransport {
    async fn event_loop(
        &self,
        terminal: &mut Terminal<CrosstermBackend<Stdout>>,
        event_rx: &mut mpsc::UnboundedReceiver<TuiEvent>,
        tx: &mpsc::Sender<IncomingMessage>,
    ) -> Result<()> {
        let user_display = self
            .user
            .lock()
            .await
            .as_ref()
            .map(|u| u.display_name.clone())
            .unwrap_or_else(|| "Guest".to_string());

        {
            let mut state = self.state.lock().await;
            let res = self.resources.lock().await.clone();
            terminal.draw(|f| Self::render(f, &mut state, &user_display, &res))?;
        }

        loop {
            tokio::select! {
                _ = tokio::time::sleep(std::time::Duration::from_millis(50)) => {
                    while event::poll(std::time::Duration::ZERO)? {
                        match event::read()? {
                            Event::Key(key) => {
                                match self.handle_key(key, tx).await {
                                    KeyAction::Continue => {}
                                    KeyAction::Quit => return Ok(()),
                                    KeyAction::Redraw => {}
                                }
                            }
                            Event::Mouse(mouse) => {
                                let area = terminal.get_frame().area();
                                self.handle_mouse(mouse, area, tx).await;
                            }
                            _ => {}
                        }
                    }
                }
                Some(evt) = event_rx.recv() => {
                    self.handle_tui_event(evt).await;
                }
            }

            let mut state = self.state.lock().await;
            if state.typing {
                state.spinner_tick = state.spinner_tick.wrapping_add(1);
            }
            if state.auto_scroll {
                state.scroll_offset = u16::MAX;
                state.auto_scroll = false;
            }
            let res = self.resources.lock().await.clone();
            terminal.draw(|f| Self::render(f, &mut state, &user_display, &res))?;
        }
    }

    async fn handle_key(
        &self,
        key: KeyEvent,
        tx: &mpsc::Sender<IncomingMessage>,
    ) -> KeyAction {
        // Global quit: Ctrl+C / Ctrl+D
        if key.modifiers.contains(KeyModifiers::CONTROL)
            && (key.code == KeyCode::Char('c') || key.code == KeyCode::Char('d'))
        {
            return KeyAction::Quit;
        }

        // F2 toggles tool panel
        if key.code == KeyCode::F(2) {
            let mut state = self.state.lock().await;
            state.tool_panel_visible = !state.tool_panel_visible;
            return KeyAction::Redraw;
        }

        // Tab toggles sidebar
        if key.code == KeyCode::Tab {
            let mut state = self.state.lock().await;
            if state.sidebar.visible {
                // Cycle panel: Messages → Conversations → close
                state.sidebar.panel = match state.sidebar.panel {
                    SidebarPanel::Messages => SidebarPanel::Conversations,
                    SidebarPanel::Conversations => {
                        state.sidebar.visible = false;
                        SidebarPanel::Messages
                    }
                };
            } else {
                state.sidebar.visible = true;
                state.sidebar.panel = SidebarPanel::Messages;
                // Sync sidebar message selection to end
                state.sidebar.selected_msg = state.messages.len().saturating_sub(1);
            }
            return KeyAction::Redraw;
        }

        // Route to sidebar or chat handler
        let sidebar_visible = self.state.lock().await.sidebar.visible;
        if sidebar_visible {
            self.handle_sidebar_key(key, tx).await
        } else {
            self.handle_chat_key(key, tx).await
        }
    }

    async fn handle_sidebar_key(
        &self,
        key: KeyEvent,
        _tx: &mpsc::Sender<IncomingMessage>,
    ) -> KeyAction {
        let mut state = self.state.lock().await;

        if key.code == KeyCode::Esc {
            state.sidebar.visible = false;
            return KeyAction::Redraw;
        }

        match state.sidebar.panel {
            SidebarPanel::Conversations => match key.code {
                KeyCode::Up => {
                    state.sidebar.selected_conv =
                        state.sidebar.selected_conv.saturating_sub(1);
                    KeyAction::Redraw
                }
                KeyCode::Down => {
                    let max = state.sidebar.conversations.len().saturating_sub(1);
                    if state.sidebar.selected_conv < max {
                        state.sidebar.selected_conv += 1;
                    }
                    KeyAction::Redraw
                }
                KeyCode::Enter => {
                    // Switch conversation
                    let idx = state.sidebar.selected_conv;
                    if let Some(conv) = state.sidebar.conversations.get(idx) {
                        let ch = conv.channel_id.clone();
                        state.active_channel_id = ch.clone();
                        state.sidebar.panel = SidebarPanel::Messages;
                        drop(state);
                        self.load_channel_messages(&ch).await;
                    }
                    KeyAction::Redraw
                }
                _ => KeyAction::Continue,
            },
            SidebarPanel::Messages => match key.code {
                KeyCode::Up => {
                    state.sidebar.selected_msg =
                        state.sidebar.selected_msg.saturating_sub(1);
                    KeyAction::Redraw
                }
                KeyCode::Down => {
                    let max = state.messages.len().saturating_sub(1);
                    if state.sidebar.selected_msg < max {
                        state.sidebar.selected_msg += 1;
                    }
                    KeyAction::Redraw
                }
                KeyCode::Enter => {
                    // Review: scroll chat to the selected message
                    let idx = state.sidebar.selected_msg;
                    // Estimate scroll position: ~3 lines per message (header + body + spacer)
                    state.scroll_offset = (idx as u16).saturating_mul(3);
                    KeyAction::Redraw
                }
                KeyCode::Char('r') => {
                    // Rewind: delete messages after selected
                    let idx = state.sidebar.selected_msg;
                    if let Some(msg) = state.messages.get(idx) {
                        if let Some(db_id) = msg.db_id {
                            let channel = state.active_channel_id.clone();
                            state.messages.truncate(idx + 1);
                            state.sidebar.selected_msg =
                                state.sidebar.selected_msg.min(state.messages.len().saturating_sub(1));
                            state.auto_scroll = true;
                            // Delete from DB
                            drop(state);
                            let mem = self.memory.lock().await;
                            if let Some(memory) = mem.as_ref() {
                                let _ = memory.delete_messages_after(&channel, db_id).await;
                            }
                        }
                    }
                    KeyAction::Redraw
                }
                KeyCode::Char('f') => {
                    // Fork: create new conversation branch from selected message
                    let idx = state.sidebar.selected_msg;
                    if let Some(msg) = state.messages.get(idx) {
                        if let Some(db_id) = msg.db_id {
                            let from_channel = state.active_channel_id.clone();
                            state.sidebar.fork_counter += 1;
                            let n = state.sidebar.fork_counter;
                            let base = self.base_channel();
                            let new_channel = format!("{base}/fork-{n}");
                            let label = format!("fork-{n}");

                            state.sidebar.conversations.push(Conversation {
                                channel_id: new_channel.clone(),
                                label,
                            });
                            state.active_channel_id = new_channel.clone();
                            state.sidebar.selected_conv =
                                state.sidebar.conversations.len() - 1;
                            state.sidebar.panel = SidebarPanel::Messages;

                            drop(state);
                            // Copy messages to new channel
                            let mem = self.memory.lock().await;
                            if let Some(memory) = mem.as_ref() {
                                let _ = memory
                                    .copy_messages_to_channel(
                                        &from_channel,
                                        &new_channel,
                                        db_id,
                                    )
                                    .await;
                            }
                            drop(mem);
                            // Load the forked conversation
                            self.load_channel_messages(&new_channel).await;
                        }
                    }
                    KeyAction::Redraw
                }
                _ => KeyAction::Continue,
            },
        }
    }

    async fn handle_chat_key(
        &self,
        key: KeyEvent,
        tx: &mpsc::Sender<IncomingMessage>,
    ) -> KeyAction {
        if key.code == KeyCode::Esc {
            return KeyAction::Quit;
        }

        let mut state = self.state.lock().await;

        match key.code {
            KeyCode::Enter if key.modifiers.contains(KeyModifiers::SHIFT) => {
                let pos = state.cursor_pos;
                state.input.insert(pos, '\n');
                state.cursor_pos += 1;
                KeyAction::Redraw
            }
            KeyCode::Enter => {
                let input = state.input.trim().to_string();
                if input.is_empty() {
                    return KeyAction::Continue;
                }

                let user_guard = self.user.lock().await;
                let user: &TuiUser = user_guard.as_ref().expect("user not set");

                if state.history.last().map(|h: &String| h.as_str()) != Some(&input) {
                    state.history.push(input.clone());
                }
                state.history_index = None;
                state.history_draft.clear();

                state.messages.push(ChatMessage {
                    db_id: None,
                    sender: user.display_name.clone(),
                    body: input.clone(),
                    is_bot: false,
                    timestamp: Self::now_str(),
                });
                state.input.clear();
                state.cursor_pos = 0;

                let channel_id = state.active_channel_id.clone();
                let msg = IncomingMessage {
                    transport: "tui".to_string(),
                    channel_id,
                    sender: user.sender_id.clone(),
                    body: input,
                    event_id: None,
                    image_data: None,
                    audio_data: None,
                    file_data: None,
                    thread_root_event_id: None,
                    system_prompt_addendum: None,
                    persona: None,
                };
                let _ = tx.send(msg).await;

                KeyAction::Redraw
            }
            KeyCode::Char(c) => {
                if state.history_index.is_some() {
                    state.history_index = None;
                    state.history_draft.clear();
                }
                let pos = state.cursor_pos;
                state.input.insert(pos, c);
                state.cursor_pos += c.len_utf8();
                KeyAction::Redraw
            }
            KeyCode::Backspace => {
                if state.cursor_pos > 0 {
                    let prev = state.input[..state.cursor_pos]
                        .char_indices()
                        .last()
                        .map(|(i, _)| i)
                        .unwrap_or(0);
                    state.input.remove(prev);
                    state.cursor_pos = prev;
                }
                KeyAction::Redraw
            }
            KeyCode::Delete => {
                let pos = state.cursor_pos;
                if pos < state.input.len() {
                    state.input.remove(pos);
                }
                KeyAction::Redraw
            }
            KeyCode::Left => {
                if state.cursor_pos > 0 {
                    state.cursor_pos = state.input[..state.cursor_pos]
                        .char_indices()
                        .last()
                        .map(|(i, _)| i)
                        .unwrap_or(0);
                }
                KeyAction::Redraw
            }
            KeyCode::Right => {
                if state.cursor_pos < state.input.len() {
                    state.cursor_pos = state.input[state.cursor_pos..]
                        .char_indices()
                        .nth(1)
                        .map(|(i, _)| state.cursor_pos + i)
                        .unwrap_or(state.input.len());
                }
                KeyAction::Redraw
            }
            KeyCode::Home => {
                state.cursor_pos = 0;
                KeyAction::Redraw
            }
            KeyCode::End => {
                state.cursor_pos = state.input.len();
                KeyAction::Redraw
            }
            KeyCode::Up if key.modifiers.contains(KeyModifiers::CONTROL) => {
                state.scroll_offset = state.scroll_offset.saturating_sub(3);
                KeyAction::Redraw
            }
            KeyCode::Down if key.modifiers.contains(KeyModifiers::CONTROL) => {
                state.scroll_offset = state.scroll_offset.saturating_add(3);
                KeyAction::Redraw
            }
            KeyCode::Up => {
                if state.input.contains('\n') {
                    state.cursor_pos = 0;
                } else {
                    state.history_back();
                }
                KeyAction::Redraw
            }
            KeyCode::Down => {
                if state.input.contains('\n') {
                    state.cursor_pos = state.input.len();
                } else {
                    state.history_forward();
                }
                KeyAction::Redraw
            }
            KeyCode::PageUp => {
                state.scroll_offset = state.scroll_offset.saturating_sub(20);
                KeyAction::Redraw
            }
            KeyCode::PageDown => {
                state.scroll_offset = state.scroll_offset.saturating_add(20);
                KeyAction::Redraw
            }
            _ => KeyAction::Continue,
        }
    }

    async fn handle_mouse(
        &self,
        mouse: MouseEvent,
        area: ratatui::layout::Rect,
        _tx: &mpsc::Sender<IncomingMessage>,
    ) {
        let mut state = self.state.lock().await;

        // Recompute layout areas to match render()
        let input_lines = state.input.lines().count().max(1) as u16;
        let input_height = (input_lines + 2).min(10);

        let (sidebar_area, main_area) = if state.sidebar.visible {
            let h = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Length(26), Constraint::Min(30)])
                .split(area);
            (Some(h[0]), h[1])
        } else {
            (None, area)
        };

        let v = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Min(5),
                Constraint::Length(input_height),
                Constraint::Length(1), // resources
                Constraint::Length(1), // status
            ])
            .split(main_area);

        let chat_area = v[0];
        let col = mouse.column;
        let row = mouse.row;

        match mouse.kind {
            MouseEventKind::Down(MouseButton::Left) => {
                // Click on sidebar?
                if let Some(sb) = sidebar_area {
                    if col >= sb.x && col < sb.x + sb.width && row >= sb.y && row < sb.y + sb.height {
                        // Recompute sidebar sub-areas
                        let conv_rows = 2 + state.sidebar.conversations.len().min(6) as u16;
                        let sb_chunks = Layout::default()
                            .direction(Direction::Vertical)
                            .constraints([
                                Constraint::Length(conv_rows),
                                Constraint::Min(5),
                                Constraint::Length(2),
                            ])
                            .split(sb);

                        if row >= sb_chunks[0].y && row < sb_chunks[0].y + sb_chunks[0].height {
                            // Clicked in conversations panel
                            state.sidebar.panel = SidebarPanel::Conversations;
                            let inner_row = row.saturating_sub(sb_chunks[0].y + 1); // -1 for border
                            let idx = inner_row as usize;
                            if idx < state.sidebar.conversations.len() {
                                state.sidebar.selected_conv = idx;
                            }
                        } else if row >= sb_chunks[1].y && row < sb_chunks[1].y + sb_chunks[1].height {
                            // Clicked in messages panel
                            state.sidebar.panel = SidebarPanel::Messages;
                            let inner_row = row.saturating_sub(sb_chunks[1].y + 1);
                            // Account for list scrolling: selected item is visible
                            let visible_h = sb_chunks[1].height.saturating_sub(2) as usize;
                            let scroll_top = state.sidebar.selected_msg.saturating_sub(visible_h / 2);
                            let idx = scroll_top + inner_row as usize;
                            if idx < state.messages.len() {
                                state.sidebar.selected_msg = idx;
                            }
                        }
                        return;
                    }
                }

                // Click on chat area — focus input (close sidebar focus)
                if col >= chat_area.x && col < chat_area.x + chat_area.width
                    && row >= chat_area.y && row < chat_area.y + chat_area.height
                {
                    // If sidebar is open, clicking chat doesn't close it but removes focus
                    // (user can still type)
                }
            }
            MouseEventKind::ScrollUp => {
                // Scroll in sidebar messages or chat depending on position
                if let Some(sb) = sidebar_area {
                    if col >= sb.x && col < sb.x + sb.width {
                        if state.sidebar.panel == SidebarPanel::Messages {
                            state.sidebar.selected_msg = state.sidebar.selected_msg.saturating_sub(3);
                        } else {
                            state.sidebar.selected_conv = state.sidebar.selected_conv.saturating_sub(1);
                        }
                        return;
                    }
                }
                state.scroll_offset = state.scroll_offset.saturating_sub(3);
            }
            MouseEventKind::ScrollDown => {
                if let Some(sb) = sidebar_area {
                    if col >= sb.x && col < sb.x + sb.width {
                        if state.sidebar.panel == SidebarPanel::Messages {
                            let max = state.messages.len().saturating_sub(1);
                            state.sidebar.selected_msg = (state.sidebar.selected_msg + 3).min(max);
                        } else {
                            let max = state.sidebar.conversations.len().saturating_sub(1);
                            state.sidebar.selected_conv = (state.sidebar.selected_conv + 1).min(max);
                        }
                        return;
                    }
                }
                state.scroll_offset = state.scroll_offset.saturating_add(3);
            }
            _ => {}
        }
    }

    async fn handle_tui_event(&self, evt: TuiEvent) {
        let mut state = self.state.lock().await;
        match evt {
            TuiEvent::BotMessage(text) => {
                state.messages.push(ChatMessage {
                    db_id: None,
                    sender: "Muninn".to_string(),
                    body: text,
                    is_bot: true,
                    timestamp: Self::now_str(),
                });
                state.typing = false;
                state.tool_indicators.clear();
                state.auto_scroll = true;
            }
            TuiEvent::Typing(typing) => {
                state.typing = typing;
            }
            TuiEvent::StreamStart => {
                state.messages.push(ChatMessage {
                    db_id: None,
                    sender: "Muninn".to_string(),
                    body: String::new(),
                    is_bot: true,
                    timestamp: Self::now_str(),
                });
                state.typing = false;
                state.auto_scroll = true;
            }
            TuiEvent::StreamDelta(delta) => {
                if let Some(msg) = state.messages.last_mut() {
                    if msg.is_bot {
                        msg.body.push_str(&delta);
                    }
                }
                state.auto_scroll = true;
            }
            TuiEvent::StreamEnd => {
                state.tool_indicators.clear();
                state.auto_scroll = true;
            }
            TuiEvent::ToolStart { name, args } => {
                let args_preview: String = args.chars().take(40).collect();
                state.tool_executions.push(ToolExecution {
                    name,
                    args_preview,
                    started_at: std::time::Instant::now(),
                    status: ToolStatus::Running,
                    duration_ms: None,
                    summary: None,
                });
                // Keep only last 10
                if state.tool_executions.len() > 10 {
                    state.tool_executions.remove(0);
                }
            }
            TuiEvent::ToolEnd { name, duration_ms, summary } => {
                // Find the matching running execution (last one with this name)
                if let Some(exec) = state.tool_executions.iter_mut().rev()
                    .find(|e| e.name == name && e.status == ToolStatus::Running)
                {
                    exec.status = ToolStatus::Done;
                    exec.duration_ms = Some(duration_ms);
                    exec.summary = Some(summary);
                }
                // Auto-clear done entries older than 30s
                let cutoff = std::time::Instant::now() - std::time::Duration::from_secs(30);
                state.tool_executions.retain(|e| {
                    e.status == ToolStatus::Running || e.started_at > cutoff
                });
            }
        }
    }

    // ── Rendering ──────────────────────────────────────────────

    fn render(f: &mut Frame, state: &mut TuiState, user_display: &str, resources: &ResourceSnapshot) {
        let area = f.area();

        let input_lines = state.input.lines().count().max(1) as u16;
        let input_height = (input_lines + 2).min(10);

        // If sidebar visible: horizontal split first
        let (sidebar_area, main_area) = if state.sidebar.visible {
            let h_chunks = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Length(26), Constraint::Min(30)])
                .split(area);
            (Some(h_chunks[0]), h_chunks[1])
        } else {
            (None, area)
        };

        // Tool panel height: 2 borders + 1 available + executions (capped at 4)
        let tool_panel_height = if state.tool_panel_visible {
            let exec_lines = state.tool_executions.len().min(4) as u16;
            2 + 1 + 1 + exec_lines // borders + available + separator + executions
        } else {
            0
        };

        let mut constraints = vec![Constraint::Min(5)]; // chat
        if tool_panel_height > 0 {
            constraints.push(Constraint::Length(tool_panel_height));
        }
        constraints.push(Constraint::Length(input_height)); // input
        constraints.push(Constraint::Length(1)); // resources
        constraints.push(Constraint::Length(1)); // status

        let v_chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints(constraints)
            .split(main_area);

        let mut idx = 0;
        Self::render_chat(f, v_chunks[idx], state);
        idx += 1;
        if tool_panel_height > 0 {
            Self::render_tool_panel(f, v_chunks[idx], state);
            idx += 1;
        }
        Self::render_input(f, v_chunks[idx], state);
        idx += 1;
        Self::render_resources(f, v_chunks[idx], resources);
        idx += 1;
        Self::render_status(f, v_chunks[idx], state, user_display);

        if let Some(sb_area) = sidebar_area {
            Self::render_sidebar(f, sb_area, state);
        }
    }

    fn render_tool_panel(f: &mut Frame, area: ratatui::layout::Rect, state: &TuiState) {
        let dim = Style::default().fg(Color::DarkGray);
        let mut lines: Vec<Line> = Vec::new();

        // Available tools line
        let tool_names = if state.available_tools.is_empty() {
            "agent".to_string()
        } else {
            state.available_tools.join("  ")
        };
        lines.push(Line::from(vec![
            Span::styled(" Available: ", dim),
            Span::styled(tool_names, Style::default().fg(Color::Gray)),
        ]));

        // Separator
        lines.push(Line::from(Span::styled(
            " ────────────────────────────────────────────",
            dim,
        )));

        // Active/recent executions
        let emoji_for = |name: &str| -> &str {
            match name {
                "agent" => "\u{1F916}",
                "web_search" => "\u{1F50D}",
                "fetch_markdown" | "fetch_html" | "fetch_full" => "\u{1F310}",
                "extract_structured" => "\u{1F9F1}",
                "screenshot" => "\u{1F4F8}",
                "probe_url" => "\u{1F4E1}",
                "shell" => "\u{1F4BB}",
                "calculate" => "\u{1F9EE}",
                "camera" => "\u{1F4F7}",
                "imagine" => "\u{1F3A8}",
                "weather" => "\u{2600}\u{FE0F}",
                "home_query" | "home_action" => "\u{1F3E0}",
                _ => "\u{2699}\u{FE0F}",
            }
        };

        for exec in state.tool_executions.iter().rev().take(4) {
            let emoji = emoji_for(&exec.name);
            let (status_text, status_style) = match exec.status {
                ToolStatus::Running => {
                    let elapsed = exec.started_at.elapsed().as_secs_f32();
                    (format!("running  {elapsed:.1}s"), Style::default().fg(Color::Yellow))
                }
                ToolStatus::Done => {
                    let ms = exec.duration_ms.unwrap_or(0);
                    let time = if ms >= 1000 {
                        format!("{:.1}s", ms as f64 / 1000.0)
                    } else {
                        format!("{ms}ms")
                    };
                    (format!("done     {time}"), Style::default().fg(Color::Green))
                }
            };

            lines.push(Line::from(vec![
                Span::styled(format!(" {emoji} "), dim),
                Span::styled(
                    format!("{}(\"{}\")", exec.name, exec.args_preview),
                    Style::default().fg(Color::White),
                ),
                Span::styled("  ", dim),
                Span::styled(status_text, status_style),
            ]));
        }

        if state.tool_executions.is_empty() {
            lines.push(Line::from(Span::styled(" No recent tool activity", dim)));
        }

        let panel = Paragraph::new(lines).block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::DarkGray))
                .title(Span::styled(
                    " Tools (F2) ",
                    Style::default().fg(Color::Blue),
                )),
        );
        f.render_widget(panel, area);
    }

    fn render_sidebar(f: &mut Frame, area: ratatui::layout::Rect, state: &TuiState) {
        // Split sidebar vertically: conversations (top) + messages (bottom) + key hints
        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(2 + state.sidebar.conversations.len().min(6) as u16),
                Constraint::Min(5),
                Constraint::Length(2),
            ])
            .split(area);

        // --- Conversations panel ---
        let conv_items: Vec<ListItem> = state
            .sidebar
            .conversations
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let marker = if c.channel_id == state.active_channel_id {
                    "▸ "
                } else {
                    "  "
                };
                let style = if state.sidebar.panel == SidebarPanel::Conversations
                    && i == state.sidebar.selected_conv
                {
                    Style::default().bg(Color::DarkGray).fg(Color::White)
                } else if c.channel_id == state.active_channel_id {
                    Style::default().fg(Color::Cyan)
                } else {
                    Style::default().fg(Color::Gray)
                };
                ListItem::new(format!("{marker}{}", c.label)).style(style)
            })
            .collect();

        let conv_border = if state.sidebar.panel == SidebarPanel::Conversations {
            Style::default().fg(Color::Cyan)
        } else {
            Style::default().fg(Color::DarkGray)
        };

        let conv_list = List::new(conv_items).block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(conv_border)
                .title(Span::styled(
                    " Conversations ",
                    Style::default().fg(Color::Cyan),
                )),
        );
        f.render_widget(conv_list, chunks[0]);

        // --- Messages panel ---
        let msg_items: Vec<ListItem> = state
            .messages
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let prefix = if m.is_bot { "⚡" } else { "▷ " };
                let body_preview: String = m
                    .body
                    .lines()
                    .next()
                    .unwrap_or("")
                    .chars()
                    .take(18)
                    .collect();
                let text = format!("{prefix}{body_preview}");
                let style = if state.sidebar.panel == SidebarPanel::Messages
                    && i == state.sidebar.selected_msg
                {
                    Style::default().bg(Color::DarkGray).fg(Color::White)
                } else if m.is_bot {
                    Style::default().fg(Color::Cyan)
                } else {
                    Style::default().fg(Color::Gray)
                };
                ListItem::new(text).style(style)
            })
            .collect();

        let msg_border = if state.sidebar.panel == SidebarPanel::Messages {
            Style::default().fg(Color::Cyan)
        } else {
            Style::default().fg(Color::DarkGray)
        };

        // Use ListState for auto-scrolling the messages list
        let selected = state.sidebar.selected_msg;
        let mut list_state = ListState::default().with_selected(Some(selected));

        let msg_list = List::new(msg_items)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(msg_border)
                    .title(Span::styled(
                        " Messages ",
                        Style::default().fg(Color::Cyan),
                    )),
            )
            .highlight_style(Style::default().bg(Color::DarkGray).fg(Color::White));

        f.render_stateful_widget(msg_list, chunks[1], &mut list_state);

        // --- Key hints ---
        let hints = Paragraph::new(vec![
            Line::from(vec![
                Span::styled("Enter", Style::default().fg(Color::Cyan)),
                Span::styled(":go ", Style::default().fg(Color::DarkGray)),
                Span::styled("r", Style::default().fg(Color::Cyan)),
                Span::styled(":rewind ", Style::default().fg(Color::DarkGray)),
                Span::styled("f", Style::default().fg(Color::Cyan)),
                Span::styled(":fork", Style::default().fg(Color::DarkGray)),
            ]),
            Line::from(vec![
                Span::styled("Tab", Style::default().fg(Color::Cyan)),
                Span::styled(":panel ", Style::default().fg(Color::DarkGray)),
                Span::styled("Esc", Style::default().fg(Color::Cyan)),
                Span::styled(":close", Style::default().fg(Color::DarkGray)),
            ]),
        ]);
        f.render_widget(hints, chunks[2]);
    }

    fn render_chat(f: &mut Frame, area: ratatui::layout::Rect, state: &mut TuiState) {
        let mut lines: Vec<Line> = Vec::new();

        for msg in &state.messages {
            let sender_style = if msg.is_bot {
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default()
                    .fg(Color::Green)
                    .add_modifier(Modifier::BOLD)
            };

            lines.push(Line::from(vec![
                Span::styled(
                    format!("[{}] ", msg.timestamp),
                    Style::default().fg(Color::DarkGray),
                ),
                Span::styled(&msg.sender, sender_style),
            ]));

            if msg.is_bot {
                lines.extend(super::tui_markdown::render_markdown(&msg.body));
            } else {
                for body_line in msg.body.lines() {
                    lines.push(Line::from(Span::styled(
                        format!("  {body_line}"),
                        Style::default().fg(Color::Gray),
                    )));
                }
            }

            lines.push(Line::from(""));
        }

        if state.typing {
            const FRAMES: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
            let tick = state.spinner_tick;
            let spin = FRAMES[tick % FRAMES.len()];

            let label = if !state.tool_indicators.is_empty() {
                format!("{} working", state.tool_indicators.join(" "))
            } else {
                "thinking".to_string()
            };

            lines.push(Line::from(vec![
                Span::styled(format!("  {spin} "), Style::default().fg(Color::Green)),
                Span::styled(label, Style::default().fg(Color::Green).add_modifier(Modifier::ITALIC)),
            ]));
        }

        // Account for wrapped rows: each source `Line` whose unicode width
        // exceeds the inner width renders as multiple rows. Without this,
        // the auto-scroll-to-bottom clamps too early and long messages get
        // truncated at the bottom of the chat pane.
        let inner_width = area.width.saturating_sub(2).max(1) as usize;
        let inner_height = area.height.saturating_sub(2);
        let total_rows: usize = lines
            .iter()
            .map(|l| {
                let w = l.width();
                if w == 0 { 1 } else { (w + inner_width - 1) / inner_width }
            })
            .sum();
        let content_height = total_rows.min(u16::MAX as usize) as u16;
        let max_scroll = content_height.saturating_sub(inner_height);
        let scroll = state.scroll_offset.min(max_scroll);
        // Write back the clamped value so scroll up/down work from the actual position
        state.scroll_offset = scroll;

        // Show active conversation label in title
        let conv_label = state
            .sidebar
            .conversations
            .iter()
            .find(|c| c.channel_id == state.active_channel_id)
            .map(|c| c.label.as_str())
            .unwrap_or("main");
        let title = format!(" Muninn [{conv_label}] ");

        let chat = Paragraph::new(lines)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(Color::DarkGray))
                    .title(Span::styled(
                        title,
                        Style::default()
                            .fg(Color::Cyan)
                            .add_modifier(Modifier::BOLD),
                    )),
            )
            .wrap(Wrap { trim: false })
            .scroll((scroll, 0));

        f.render_widget(chat, area);

        if content_height > inner_height {
            let mut scrollbar_state =
                ScrollbarState::new(max_scroll as usize).position(scroll as usize);
            f.render_stateful_widget(
                Scrollbar::new(ScrollbarOrientation::VerticalRight)
                    .begin_symbol(None)
                    .end_symbol(None),
                area.inner(Margin {
                    vertical: 1,
                    horizontal: 0,
                }),
                &mut scrollbar_state,
            );
        }
    }

    fn render_input(f: &mut Frame, area: ratatui::layout::Rect, state: &TuiState) {
        let prompt_style = Style::default()
            .fg(Color::Cyan)
            .add_modifier(Modifier::BOLD);

        let input_lines: Vec<&str> = if state.input.is_empty() {
            vec![""]
        } else {
            state.input.split('\n').collect()
        };

        let lines: Vec<Line> = input_lines
            .iter()
            .enumerate()
            .map(|(i, line)| {
                if i == 0 {
                    Line::from(vec![Span::styled("> ", prompt_style), Span::raw(*line)])
                } else {
                    Line::from(vec![Span::styled("  ", prompt_style), Span::raw(*line)])
                }
            })
            .collect();

        let hint = if input_lines.len() > 1 {
            " Message (Shift+Enter: newline) "
        } else {
            " Message "
        };

        let input = Paragraph::new(lines).block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::DarkGray))
                .title(Span::styled(hint, Style::default().fg(Color::DarkGray))),
        );

        f.render_widget(input, area);

        // Cursor position
        if !state.sidebar.visible || !matches!(state.sidebar.panel, SidebarPanel::Messages | SidebarPanel::Conversations) {
            // Only show cursor when chat input is focused
        }
        let text_before_cursor = &state.input[..state.cursor_pos];
        let cursor_row = text_before_cursor.matches('\n').count() as u16;
        let cursor_col = text_before_cursor
            .rsplit('\n')
            .next()
            .map(|s| s.len())
            .unwrap_or(text_before_cursor.len()) as u16;

        f.set_cursor_position((
            area.x + 1 + 2 + cursor_col,
            area.y + 1 + cursor_row,
        ));
    }

    fn render_resources(f: &mut Frame, area: ratatui::layout::Rect, res: &ResourceSnapshot) {
        let dim = Style::default().fg(Color::DarkGray);
        let label = Style::default().fg(Color::Blue);
        let val_style = |pct: f32| -> Style {
            if pct > 90.0 {
                Style::default().fg(Color::Red).add_modifier(Modifier::BOLD)
            } else if pct > 70.0 {
                Style::default().fg(Color::Yellow)
            } else {
                Style::default().fg(Color::Green)
            }
        };

        let cpu_pct = res.cpu_percent;
        let ram_pct = if res.ram_total_gb > 0.0 {
            res.ram_used_gb / res.ram_total_gb * 100.0
        } else {
            0.0
        };

        // System-wide stats
        let mut spans = vec![
            Span::styled(" sys", label),
            Span::styled(" cpu ", dim),
            Span::styled(format!("{cpu_pct:.0}%"), val_style(cpu_pct)),
            Span::styled(" ram ", dim),
            Span::styled(
                format!("{:.1}/{:.0}G", res.ram_used_gb, res.ram_total_gb),
                val_style(ram_pct),
            ),
        ];

        // GPU (system-wide)
        if let Some(gpu) = &res.gpu {
            let gpu_pct = gpu.util_percent as f32;
            let vram_pct = if gpu.mem_total_mb > 0 {
                gpu.mem_used_mb as f32 / gpu.mem_total_mb as f32 * 100.0
            } else {
                0.0
            };
            spans.push(Span::styled(" gpu ", dim));
            spans.push(Span::styled(format!("{}%", gpu.util_percent), val_style(gpu_pct)));
            spans.push(Span::styled(" vram ", dim));
            spans.push(Span::styled(
                format!("{}/{}M", gpu.mem_used_mb, gpu.mem_total_mb),
                val_style(vram_pct),
            ));
        }

        // Process stats (muninn)
        spans.push(Span::styled(" │ ", dim));
        spans.push(Span::styled("muninn", label));
        spans.push(Span::styled(" cpu ", dim));
        spans.push(Span::styled(
            format!("{:.0}%", res.proc_cpu_percent),
            val_style(res.proc_cpu_percent),
        ));
        spans.push(Span::styled(" ram ", dim));
        let proc_ram_str = if res.proc_ram_mb >= 1024.0 {
            format!("{:.1}G", res.proc_ram_mb / 1024.0)
        } else {
            format!("{:.0}M", res.proc_ram_mb)
        };
        spans.push(Span::styled(proc_ram_str, Style::default().fg(Color::Gray)));

        // LLM connection status
        spans.push(Span::styled(" │ ", dim));
        spans.push(Span::styled("llm ", dim));
        if res.llm_connected {
            let model_name = res.llm_model.as_deref().unwrap_or("connected");
            spans.push(Span::styled(
                format!("● {model_name}"),
                Style::default().fg(Color::Green),
            ));
        } else {
            spans.push(Span::styled(
                "● disconnected",
                Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
            ));
        }

        let bar = Paragraph::new(Line::from(spans)).style(Style::default().bg(Color::Black));
        f.render_widget(bar, area);
    }

    fn render_status(
        f: &mut Frame,
        area: ratatui::layout::Rect,
        state: &TuiState,
        user_display: &str,
    ) {
        let msg_count = state.messages.len();
        let status = Line::from(vec![
            Span::styled(
                " Muninn v0.5.0",
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(" │ ", Style::default().fg(Color::DarkGray)),
            Span::styled(user_display, Style::default().fg(Color::Green)),
            Span::styled(" │ ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                format!("Messages: {msg_count}"),
                Style::default().fg(Color::Gray),
            ),
            Span::styled(" │ ", Style::default().fg(Color::DarkGray)),
            if state.typing {
                Span::styled("Processing...", Style::default().fg(Color::Yellow))
            } else {
                Span::styled("Ready", Style::default().fg(Color::Green))
            },
            Span::styled(" │ ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                "Tab: sidebar  F2: tools  ↑↓: history  Esc: quit",
                Style::default().fg(Color::DarkGray),
            ),
        ]);

        let status_bar = Paragraph::new(status).style(Style::default().bg(Color::Black));
        f.render_widget(status_bar, area);
    }
}

enum KeyAction {
    Continue,
    Quit,
    Redraw,
}
