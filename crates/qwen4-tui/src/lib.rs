use anyhow::Result;
use crossterm::{
    event::{self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyModifiers},
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use qwen4_agent::bash::BashResult;
use qwen4_agent::harness::{AgentConfig, AgentEvent, HarnessMode, run_agent_task_universal};
use qwen4_agent::meter::{ContextEditEvent, CumulativeMeter, MeterMode};
use qwen4_agent::session::SessionStore;
use qwen4_core::chat::{ChatMessage, ReasoningEffort, parse_qwen4_output};
use qwen4_core::engine::{CheckpointSummary, EngineInfo, InferenceEngine, SamplingParams, TurnMetrics};
use qwen4_core::tokenizer::Qwen4Tokenizer;
use ratatui::{
    Frame, Terminal,
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Cell, Gauge, Paragraph, Row, Table, Wrap},
};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Chat,
    Context,
    Shell,
    Stats,
    Models,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspaceMode {
    Chat,
    Agent,
}

#[derive(Debug, Clone)]
pub struct DiscoveredModel {
    pub name: String,
    pub path: PathBuf,
    pub size_bytes: u64,
}

pub type ModelSwitchFn = Box<dyn Fn(&Path) -> Result<(Box<dyn InferenceEngine>, Option<Arc<Qwen4Tokenizer>>)> + Send + 'static>;

#[derive(Debug, Clone)]
pub enum FeedEntry {
    User(String),
    Model {
        reasoning: String,
        content: String,
    },
    Shell {
        command: String,
        exit_code: Option<i32>,
        elapsed_ms: u64,
        stdout: String,
        stderr: String,
    },
    ContextEdit(ContextEditEvent),
    Notice(String),
}

enum UiCmd {
    Submit {
        text: String,
        mode: WorkspaceMode,
        effort: ReasoningEffort,
    },
    SwitchModel(PathBuf),
    ExportTrace(PathBuf),
    Shutdown,
}

enum WorkerMsg {
    Feed(FeedEntry),
    StreamDelta(String),
    ModelSwitched {
        info: EngineInfo,
        messages: Vec<ChatMessage>,
    },
    TurnDone {
        metrics: TurnMetrics,
        meter: CumulativeMeter,
        revision: u64,
        messages: Vec<ChatMessage>,
        checkpoints: Vec<CheckpointSummary>,
    },
    ContextEdited(ContextEditEvent),
    ShellStarted {
        command: String,
    },
    ShellFinished {
        command: String,
        result: BashResult,
    },
    Status(String),
    Idle,
}

pub struct TuiOptions {
    pub refresh_ms: u64,
    pub initial_mode: WorkspaceMode,
    pub reasoning_effort: ReasoningEffort,
    pub harness: HarnessMode,
    pub meter_mode: MeterMode,
    pub sampling: SamplingParams,
    pub available_models: Vec<DiscoveredModel>,
}

impl Default for TuiOptions {
    fn default() -> Self {
        Self {
            refresh_ms: 66, // ~15 Hz modest refresh rate, decoupled from GPU decode loop
            initial_mode: WorkspaceMode::Agent,
            reasoning_effort: ReasoningEffort::High,
            harness: HarnessMode::FreehandNoEdit,
            meter_mode: MeterMode::Basic,
            sampling: SamplingParams::default(),
            available_models: Vec::new(),
        }
    }
}

pub fn run_tui(
    engine: Box<dyn InferenceEngine>,
    tokenizer: Arc<Qwen4Tokenizer>,
    session: SessionStore,
    opts: TuiOptions,
) -> Result<()> {
    run_tui_universal(engine, Some(tokenizer), session, opts, None)
}

pub fn run_tui_universal(
    mut engine: Box<dyn InferenceEngine>,
    mut tokenizer: Option<Arc<Qwen4Tokenizer>>,
    mut session: SessionStore,
    opts: TuiOptions,
    model_switcher: Option<ModelSwitchFn>,
) -> Result<()> {
    let info = engine.info();
    let cancel = Arc::new(AtomicBool::new(false));
    let (cmd_tx, cmd_rx): (Sender<UiCmd>, Receiver<UiCmd>) = mpsc::channel();
    let (msg_tx, msg_rx): (Sender<WorkerMsg>, Receiver<WorkerMsg>) = mpsc::channel();

    let worker_cancel = Arc::clone(&cancel);
    let harness_mode = opts.harness;
    let meter_mode = opts.meter_mode;
    let base_sampling = opts.sampling.clone();
    let session_dir_copy = session.session_dir.clone();
    let available_models = opts.available_models.clone();

    let worker = thread::spawn(move || {
        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                UiCmd::Shutdown => break,
                UiCmd::ExportTrace(dest) => {
                    let msg = match std::fs::copy(&session.events_path, &dest) {
                        Ok(_) => format!("Exported trace to {}", dest.display()),
                        Err(e) => format!("Export failed: {e}"),
                    };
                    let _ = msg_tx.send(WorkerMsg::Feed(FeedEntry::Notice(msg)));
                }
                UiCmd::SwitchModel(path) => {
                    let Some(ref switcher) = model_switcher else {
                        let _ = msg_tx.send(WorkerMsg::Feed(FeedEntry::Notice(
                            "Model switching is unavailable in this session".into(),
                        )));
                        let _ = msg_tx.send(WorkerMsg::Idle);
                        continue;
                    };
                    let _ = msg_tx.send(WorkerMsg::Status(format!(
                        "Loading {}...",
                        path.file_name().and_then(|s| s.to_str()).unwrap_or("model")
                    )));
                    // Drop the current engine first so VRAM is freed cleanly before loading the new model
                    let old_info = engine.info();
                    let _ = engine.reset_state();
                    drop(engine);
                    match switcher(&path) {
                        Ok((new_eng, new_tok)) => {
                            let new_info = new_eng.info();
                            engine = new_eng;
                            tokenizer = new_tok;
                            let _ = msg_tx.send(WorkerMsg::ModelSwitched {
                                info: new_info.clone(),
                                messages: session.messages().to_vec(),
                            });
                            let _ = msg_tx.send(WorkerMsg::Feed(FeedEntry::Notice(format!(
                                "Switched model to {} ({}, {}, tools={})",
                                new_info.model_name,
                                new_info.architecture,
                                new_info.quant,
                                if new_info.supports_tools { "yes" } else { "no" }
                            ))));
                            let _ = msg_tx.send(WorkerMsg::Status("Ready".into()));
                        }
                        Err(e) => {
                            let _ = msg_tx.send(WorkerMsg::Feed(FeedEntry::Notice(format!(
                                "Model switch failed ({e}); restoring previous model..."
                            ))));
                            match switcher(Path::new(&old_info.model_path)) {
                                Ok((restored, restored_tok)) => {
                                    engine = restored;
                                    tokenizer = restored_tok;
                                    let _ = msg_tx.send(WorkerMsg::Status("Restored previous model".into()));
                                }
                                Err(e2) => {
                                    let _ = msg_tx.send(WorkerMsg::Feed(FeedEntry::Notice(format!(
                                        "Fatal: could not restore previous model: {e2}"
                                    ))));
                                    break;
                                }
                            }
                        }
                    }
                    let _ = msg_tx.send(WorkerMsg::Idle);
                }
                UiCmd::Submit { text, mode, effort } => {
                    worker_cancel.store(false, Ordering::Relaxed);
                    let _ = msg_tx.send(WorkerMsg::Feed(FeedEntry::User(text.clone())));
                    match mode {
                        WorkspaceMode::Chat => {
                            let _ = msg_tx.send(WorkerMsg::Status("Generating (Chat)...".into()));
                            if let Err(e) = session.push_message(ChatMessage::user(text)) {
                                let _ = msg_tx.send(WorkerMsg::Feed(FeedEntry::Notice(format!("Session error: {e}"))));
                                let _ = msg_tx.send(WorkerMsg::Idle);
                                continue;
                            }
                            let tok_res = match engine.format_chat(
                                session.messages(),
                                &[],
                                effort,
                                true,
                                true,
                            ) {
                                Ok(Some(fmt)) => {
                                    engine.set_stop_strings(fmt.additional_stops);
                                    Ok(fmt.tokens)
                                }
                                Ok(None) => match tokenizer.as_deref() {
                                    Some(t) => t.encode_chat(session.messages(), &[], effort, true, true),
                                    None => Err(anyhow::anyhow!("no chat formatter available")),
                                },
                                Err(e) => Err(e),
                            };
                            let tokens = match tok_res {
                                Ok(t) => t,
                                Err(e) => {
                                    let _ = msg_tx.send(WorkerMsg::Feed(FeedEntry::Notice(format!("Tokenize error: {e}"))));
                                    let _ = msg_tx.send(WorkerMsg::Idle);
                                    continue;
                                }
                            };
                            let tx_tok = msg_tx.clone();
                            match engine.generate(&tokens, &base_sampling, &worker_cancel, &mut |_, piece| {
                                let _ = tx_tok.send(WorkerMsg::StreamDelta(piece.to_string()));
                            }) {
                                Ok(gen_res) => {
                                    let parsed = engine
                                        .parse_chat_output(&gen_res.text, &gen_res.generated_token_ids, effort)
                                        .ok()
                                        .flatten()
                                        .or_else(|| parse_qwen4_output(&gen_res.text, effort).ok())
                                        .unwrap_or_else(|| qwen4_core::chat::ParsedAssistantOutput {
                                            reasoning: String::new(),
                                            content: gen_res.text.clone(),
                                            tool_calls: Vec::new(),
                                            raw: gen_res.text.clone(),
                                        });
                                    let _ = session.push_message(ChatMessage::assistant(
                                        parsed.content.clone(),
                                        if parsed.reasoning.is_empty() { None } else { Some(parsed.reasoning.clone()) },
                                        Vec::new(),
                                    ));
                                    let _ = engine.save_checkpoint("chat_turn");
                                    let mut m = CumulativeMeter::default();
                                    m.active_context_tokens = tokens.len() + gen_res.metrics.generated_tokens;
                                    m.context_limit = engine.info().context_limit;
                                    m.reused_prefix_tokens = gen_res.metrics.cached_prefix_tokens;
                                    m.replayed_tokens = gen_res.metrics.replayed_tokens;
                                    m.cumulative_generated_tokens = gen_res.metrics.generated_tokens;
                                    let _ = msg_tx.send(WorkerMsg::Feed(FeedEntry::Model {
                                        reasoning: parsed.reasoning,
                                        content: parsed.content,
                                    }));
                                    let _ = msg_tx.send(WorkerMsg::TurnDone {
                                        metrics: gen_res.metrics,
                                        meter: m,
                                        revision: session.revision(),
                                        messages: session.messages().to_vec(),
                                        checkpoints: engine.list_checkpoints(),
                                    });
                                }
                                Err(e) => {
                                    let _ = msg_tx.send(WorkerMsg::Feed(FeedEntry::Notice(format!("Inference error: {e}"))));
                                }
                            }
                            let _ = msg_tx.send(WorkerMsg::Idle);
                        }
                        WorkspaceMode::Agent => {
                            let _ = msg_tx.send(WorkerMsg::Status("Running agent...".into()));
                            let cfg = AgentConfig {
                                harness: harness_mode,
                                meter_mode,
                                reasoning_effort: effort,
                                sampling: base_sampling.clone(),
                                ..Default::default()
                            };
                            let tx_ev = msg_tx.clone();
                            let mut active_cmd = String::new();
                            let mut last_turn_metrics = TurnMetrics::default();
                            let res = run_agent_task_universal(
                                engine.as_mut(),
                                tokenizer.as_deref(),
                                &mut session,
                                &text,
                                &cfg,
                                &worker_cancel,
                                &mut |ev| match ev {
                                    AgentEvent::TurnStart { turn, revision, prompt_tokens } => {
                                        let _ = tx_ev.send(WorkerMsg::Status(format!(
                                            "Turn {turn} | rev {revision:02} | ctx {prompt_tokens}"
                                        )));
                                    }
                                    AgentEvent::Token { text, .. } => {
                                        let _ = tx_ev.send(WorkerMsg::StreamDelta(text));
                                    }
                                    AgentEvent::AssistantMessage { reasoning, content, .. } => {
                                        let _ = tx_ev.send(WorkerMsg::Feed(FeedEntry::Model { reasoning, content }));
                                    }
                                    AgentEvent::ToolStart { command, .. } => {
                                        active_cmd = command.clone();
                                        let _ = tx_ev.send(WorkerMsg::ShellStarted { command });
                                    }
                                    AgentEvent::ToolEnd { result, .. } => {
                                        let _ = tx_ev.send(WorkerMsg::ShellFinished {
                                            command: active_cmd.clone(),
                                            result,
                                        });
                                    }
                                    AgentEvent::ContextEdited(ev) => {
                                        let _ = tx_ev.send(WorkerMsg::ContextEdited(ev.clone()));
                                        let _ = tx_ev.send(WorkerMsg::Feed(FeedEntry::ContextEdit(ev)));
                                    }
                                    AgentEvent::ContextEditRejected { error } => {
                                        let _ = tx_ev.send(WorkerMsg::Feed(FeedEntry::Notice(format!("Edit rejected: {error}"))));
                                    }
                                    AgentEvent::TurnMetrics { metrics, .. } => {
                                        last_turn_metrics = metrics;
                                    }
                                    AgentEvent::Finished { .. } => {}
                                },
                            );
                            match res {
                                Ok(outcome) => {
                                    let _ = msg_tx.send(WorkerMsg::TurnDone {
                                        metrics: last_turn_metrics,
                                        meter: outcome.meter,
                                        revision: session.revision(),
                                        messages: session.messages().to_vec(),
                                        checkpoints: engine.list_checkpoints(),
                                    });
                                    let _ = msg_tx.send(WorkerMsg::Status(format!("Agent {}", outcome.status)));
                                }
                                Err(e) => {
                                    let _ = msg_tx.send(WorkerMsg::Feed(FeedEntry::Notice(format!("Agent error: {e}"))));
                                }
                            }
                            let _ = msg_tx.send(WorkerMsg::Idle);
                        }
                    }
                }
            }
        }
    });

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let mut state = UiState::new(
        info,
        opts.initial_mode,
        opts.reasoning_effort,
        session_dir_copy,
        available_models,
    );
    let tick = Duration::from_millis(opts.refresh_ms.max(16));

    loop {
        while let Ok(msg) = msg_rx.try_recv() {
            state.apply(msg);
        }

        terminal.draw(|f| draw_ui(f, &state))?;

        if event::poll(tick)? {
            if let Event::Key(key) = event::read()? {
                match (key.code, key.modifiers) {
                    (KeyCode::Char('q'), KeyModifiers::CONTROL) => break,
                    (KeyCode::Char('c'), KeyModifiers::CONTROL) => {
                        if state.busy {
                            cancel.store(true, Ordering::Relaxed);
                            state.status = "Cancelling active turn / shell...".into();
                        } else {
                            break;
                        }
                    }
                    (KeyCode::Esc, _) if state.busy => {
                        cancel.store(true, Ordering::Relaxed);
                        state.status = "Cancelling active turn / shell...".into();
                    }
                    (KeyCode::F(1), _) => state.tab = Tab::Chat,
                    (KeyCode::F(2), _) => state.tab = Tab::Context,
                    (KeyCode::F(3), _) => state.tab = Tab::Shell,
                    (KeyCode::F(4), _) => state.tab = Tab::Stats,
                    (KeyCode::F(5), _) => state.tab = Tab::Models,
                    (KeyCode::Char('a'), KeyModifiers::CONTROL) if !state.busy => {
                        state.mode = match state.mode {
                            WorkspaceMode::Chat => WorkspaceMode::Agent,
                            WorkspaceMode::Agent => WorkspaceMode::Chat,
                        };
                    }
                    (KeyCode::Char('t'), KeyModifiers::CONTROL) if !state.busy => {
                        state.effort = match state.effort {
                            ReasoningEffort::High => ReasoningEffort::Low,
                            ReasoningEffort::Low => ReasoningEffort::Off,
                            ReasoningEffort::Off => ReasoningEffort::Xhigh,
                            ReasoningEffort::Xhigh => ReasoningEffort::High,
                        };
                    }
                    (KeyCode::Char('e'), KeyModifiers::CONTROL) => {
                        let dest = state.session_dir.join("trace_export.jsonl");
                        let _ = cmd_tx.send(UiCmd::ExportTrace(dest));
                    }
                    (KeyCode::Up, _) => {
                        if state.tab == Tab::Models {
                            state.selected_model = state.selected_model.saturating_sub(1);
                        } else {
                            state.scroll = state.scroll.saturating_sub(2);
                        }
                    }
                    (KeyCode::Down, _) => {
                        if state.tab == Tab::Models {
                            if !state.available_models.is_empty() {
                                state.selected_model = (state.selected_model + 1)
                                    .min(state.available_models.len() - 1);
                            }
                        } else {
                            state.scroll = state.scroll.saturating_add(2);
                        }
                    }
                    (KeyCode::Enter, _) if state.tab == Tab::Models && !state.busy => {
                        if let Some(m) = state.available_models.get(state.selected_model).cloned() {
                            state.busy = true;
                            state.tab = Tab::Chat;
                            state.status = format!("Switching to {}...", m.name);
                            let _ = cmd_tx.send(UiCmd::SwitchModel(m.path));
                        }
                    }
                    (KeyCode::Enter, _) if !state.busy && !state.input.trim().is_empty() => {
                        let text = std::mem::take(&mut state.input);
                        state.busy = true;
                        state.streaming_buf.clear();
                        let _ = cmd_tx.send(UiCmd::Submit {
                            text,
                            mode: state.mode,
                            effort: state.effort,
                        });
                    }
                    (KeyCode::Backspace, _) => {
                        state.input.pop();
                    }
                    (KeyCode::Char(c), KeyModifiers::NONE | KeyModifiers::SHIFT) => {
                        state.input.push(c);
                    }
                    _ => {}
                }
            }
        }
    }

    cancel.store(true, Ordering::Relaxed);
    let _ = cmd_tx.send(UiCmd::Shutdown);
    let _ = worker.join();

    disable_raw_mode()?;
    execute!(
        terminal.backend_mut(),
        LeaveAlternateScreen,
        DisableMouseCapture
    )?;
    terminal.show_cursor()?;
    Ok(())
}

struct UiState {
    info: EngineInfo,
    tab: Tab,
    mode: WorkspaceMode,
    effort: ReasoningEffort,
    session_dir: PathBuf,
    available_models: Vec<DiscoveredModel>,
    selected_model: usize,
    status: String,
    busy: bool,
    input: String,
    streaming_buf: String,
    feed: Vec<FeedEntry>,
    shell_history: Vec<(String, Option<BashResult>)>,
    context_edits: Vec<ContextEditEvent>,
    messages: Vec<ChatMessage>,
    checkpoints: Vec<CheckpointSummary>,
    last_metrics: TurnMetrics,
    all_itl_ms: Vec<f64>,
    meter: CumulativeMeter,
    revision: u64,
    scroll: u16,
}

impl UiState {
    fn new(
        info: EngineInfo,
        mode: WorkspaceMode,
        effort: ReasoningEffort,
        session_dir: PathBuf,
        available_models: Vec<DiscoveredModel>,
    ) -> Self {
        let mut meter = CumulativeMeter::default();
        meter.context_limit = info.context_limit;
        let selected_model = available_models
            .iter()
            .position(|m| m.path.display().to_string() == info.model_path)
            .unwrap_or(0);
        Self {
            info,
            tab: Tab::Chat,
            mode,
            effort,
            session_dir,
            available_models,
            selected_model,
            status: "Ready".into(),
            busy: false,
            input: String::new(),
            streaming_buf: String::new(),
            feed: Vec::new(),
            shell_history: Vec::new(),
            context_edits: Vec::new(),
            messages: Vec::new(),
            checkpoints: Vec::new(),
            last_metrics: TurnMetrics::default(),
            all_itl_ms: Vec::new(),
            meter,
            revision: 1,
            scroll: 0,
        }
    }

    fn apply(&mut self, msg: WorkerMsg) {
        match msg {
            WorkerMsg::Feed(entry) => {
                if matches!(entry, FeedEntry::Model { .. }) {
                    self.streaming_buf.clear();
                }
                self.feed.push(entry);
            }
            WorkerMsg::StreamDelta(delta) => {
                self.streaming_buf.push_str(&delta);
            }
            WorkerMsg::ModelSwitched { info, messages } => {
                self.info = info;
                self.messages = messages;
                self.checkpoints.clear();
                self.last_metrics = TurnMetrics::default();
                self.all_itl_ms.clear();
                self.meter = CumulativeMeter {
                    context_limit: self.info.context_limit,
                    ..Default::default()
                };
            }
            WorkerMsg::TurnDone {
                metrics,
                meter,
                revision,
                messages,
                checkpoints,
            } => {
                if metrics.generated_tokens > 0 || metrics.ttft_ms > 0.0 {
                    self.all_itl_ms.extend_from_slice(&metrics.inter_token_latencies_ms);
                    self.last_metrics = metrics;
                }
                self.meter = meter;
                self.revision = revision;
                self.messages = messages;
                self.checkpoints = checkpoints;
            }
            WorkerMsg::ContextEdited(ev) => {
                self.context_edits.push(ev);
            }
            WorkerMsg::ShellStarted { command } => {
                self.shell_history.push((command.clone(), None));
                self.feed.push(FeedEntry::Shell {
                    command,
                    exit_code: None,
                    elapsed_ms: 0,
                    stdout: String::new(),
                    stderr: String::new(),
                });
            }
            WorkerMsg::ShellFinished { command, result } => {
                if let Some(last) = self.shell_history.last_mut() {
                    last.1 = Some(result.clone());
                }
                if let Some(FeedEntry::Shell {
                    exit_code,
                    elapsed_ms,
                    stdout,
                    stderr,
                    ..
                }) = self.feed.last_mut()
                {
                    *exit_code = Some(result.exit_code);
                    *elapsed_ms = result.elapsed_ms;
                    *stdout = result.stdout.clone();
                    *stderr = result.stderr.clone();
                } else {
                    self.feed.push(FeedEntry::Shell {
                        command,
                        exit_code: Some(result.exit_code),
                        elapsed_ms: result.elapsed_ms,
                        stdout: result.stdout,
                        stderr: result.stderr,
                    });
                }
            }
            WorkerMsg::Status(s) => self.status = s,
            WorkerMsg::Idle => {
                self.busy = false;
                if self.status.starts_with("Generating")
                    || self.status.starts_with("Running")
                    || self.status.starts_with("Loading")
                    || self.status.starts_with("Switching")
                {
                    self.status = "Ready".into();
                }
            }
        }
    }
}

fn draw_ui(f: &mut Frame, s: &UiState) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(6),
            Constraint::Min(8),
            Constraint::Length(3),
            Constraint::Length(1),
        ])
        .split(f.area());

    draw_header(f, chunks[0], s);
    match s.tab {
        Tab::Chat => draw_chat(f, chunks[1], s),
        Tab::Context => draw_context(f, chunks[1], s),
        Tab::Shell => draw_shell(f, chunks[1], s),
        Tab::Stats => draw_stats(f, chunks[1], s),
        Tab::Models => draw_models(f, chunks[1], s),
    }
    draw_input(f, chunks[2], s);
    draw_footer(f, chunks[3], s);
}

fn draw_header(f: &mut Frame, area: Rect, s: &UiState) {
    let model_label = if !s.info.model_name.is_empty() {
        s.info.model_name.as_str()
    } else {
        Path::new(&s.info.model_path)
            .file_stem()
            .and_then(|x| x.to_str())
            .unwrap_or("model")
    };
    let title = format!(
        " {} ({}) ─ {} ─ {} ─ {:?} ─ tools:{} ─ think:{} ",
        model_label,
        if s.info.architecture.is_empty() { "gguf" } else { s.info.architecture.as_str() },
        s.info.backend.label(),
        s.info.quant,
        s.mode,
        if s.info.supports_tools { "yes" } else { "no" },
        s.effort.as_str()
    );
    let block = Block::default().title(title).borders(Borders::ALL);
    let inner = block.inner(area);
    f.render_widget(block, area);

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(2), Constraint::Length(1), Constraint::Length(1)])
        .split(inner);

    let cache_pct = if s.meter.active_context_tokens > 0 {
        (s.meter.reused_prefix_tokens as f64 / s.meter.active_context_tokens as f64) * 100.0
    } else {
        0.0
    };
    let metrics_line = Line::from(vec![
        Span::styled(" TTFT ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            format!("{:>6.1} ms   ", s.last_metrics.ttft_ms),
            Style::default().add_modifier(Modifier::BOLD),
        ),
        Span::styled("Decode ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            format!("{:>5.1} t/s   ", s.last_metrics.decode_tok_per_s),
            Style::default().add_modifier(Modifier::BOLD),
        ),
        Span::styled("Prefill ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            format!("{:>6.1} t/s   ", s.last_metrics.prefill_tok_per_s),
            Style::default().add_modifier(Modifier::BOLD),
        ),
        Span::styled("Cache ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            format!("{:>5.1}%   ", cache_pct),
            Style::default().add_modifier(Modifier::BOLD),
        ),
        Span::styled(format!("  [{}]", s.status), Style::default().fg(Color::Cyan)),
    ]);
    f.render_widget(Paragraph::new(metrics_line), rows[0]);

    let vram_used = if s.last_metrics.vram_used_bytes > 0 {
        s.last_metrics.vram_used_bytes
    } else {
        s.info.vram_used_bytes
    };
    let vram_total = s.info.vram_total_bytes.max(1);
    let vram_ratio = (vram_used as f64 / vram_total as f64).clamp(0.0, 1.0);
    let vram_gauge = Gauge::default()
        .gauge_style(Style::default().fg(Color::Green))
        .ratio(vram_ratio)
        .label(format!(
            "VRAM {:.1} / {:.1} GB",
            vram_used as f64 / 1e9,
            vram_total as f64 / 1e9
        ));
    f.render_widget(vram_gauge, rows[1]);

    let ctx_ratio = (s.meter.active_context_tokens as f64 / s.info.context_limit.max(1) as f64)
        .clamp(0.0, 1.0);
    let ctx_gauge = Gauge::default()
        .gauge_style(Style::default().fg(Color::Blue))
        .ratio(ctx_ratio)
        .label(format!(
            "Context {} / {} tokens (rev {:02})",
            s.meter.active_context_tokens, s.info.context_limit, s.revision
        ));
    f.render_widget(ctx_gauge, rows[2]);
}

fn draw_chat(f: &mut Frame, area: Rect, s: &UiState) {
    let mut lines: Vec<Line> = Vec::new();
    for entry in &s.feed {
        match entry {
            FeedEntry::User(text) => {
                lines.push(Line::from(Span::styled(
                    "USER",
                    Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD),
                )));
                for l in text.lines() {
                    lines.push(Line::from(l.to_string()));
                }
                lines.push(Line::from(""));
            }
            FeedEntry::Model { reasoning, content } => {
                lines.push(Line::from(Span::styled(
                    "MODEL",
                    Style::default().fg(Color::Green).add_modifier(Modifier::BOLD),
                )));
                if !reasoning.is_empty() {
                    lines.push(Line::from(Span::styled(
                        format!("<think> {} chars </think>", reasoning.len()),
                        Style::default().fg(Color::DarkGray),
                    )));
                }
                for l in content.lines() {
                    lines.push(Line::from(l.to_string()));
                }
                lines.push(Line::from(""));
            }
            FeedEntry::Shell {
                command,
                exit_code,
                elapsed_ms,
                stdout,
                stderr,
            } => {
                let st = match exit_code {
                    Some(c) => format!("exit={c} ({elapsed_ms} ms)"),
                    None => "running...".into(),
                };
                lines.push(Line::from(vec![
                    Span::styled("SHELL ", Style::default().fg(Color::Magenta).add_modifier(Modifier::BOLD)),
                    Span::styled(st, Style::default().fg(Color::DarkGray)),
                ]));
                lines.push(Line::from(format!("$ {command}")));
                for l in stdout.lines().take(12) {
                    lines.push(Line::from(Span::styled(l.to_string(), Style::default().fg(Color::Gray))));
                }
                for l in stderr.lines().take(6) {
                    lines.push(Line::from(Span::styled(l.to_string(), Style::default().fg(Color::Red))));
                }
                lines.push(Line::from(""));
            }
            FeedEntry::ContextEdit(ev) => {
                lines.push(Line::from(Span::styled(
                    "CONTEXT",
                    Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
                )));
                lines.push(Line::from(format!(
                    "Revision {:02} → {:02} | {} → {} tokens",
                    ev.revision.saturating_sub(1),
                    ev.revision,
                    ev.previous_tokens,
                    ev.current_tokens
                )));
                lines.push(Line::from(format!(
                    "Reused: {} | Recomputed: {} | restore {:.1} ms | replay {:.1} ms",
                    ev.restored_checkpoint_tokens, ev.replayed_tokens, ev.restore_ms, ev.replay_ms
                )));
                lines.push(Line::from(""));
            }
            FeedEntry::Notice(msg) => {
                lines.push(Line::from(Span::styled(
                    format!("[{msg}]"),
                    Style::default().fg(Color::Yellow),
                )));
            }
        }
    }
    if !s.streaming_buf.is_empty() {
        lines.push(Line::from(Span::styled(
            "MODEL (streaming)",
            Style::default().fg(Color::Green).add_modifier(Modifier::BOLD),
        )));
        for l in s.streaming_buf.lines() {
            lines.push(Line::from(l.to_string()));
        }
    }

    let p = Paragraph::new(lines)
        .block(Block::default().title(" Session ").borders(Borders::ALL))
        .wrap(Wrap { trim: false })
        .scroll((s.scroll, 0));
    f.render_widget(p, area);
}

fn draw_context(f: &mut Frame, area: Rect, s: &UiState) {
    let halves = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
        .split(area);

    let msg_rows: Vec<Row> = s
        .messages
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let preview: String = m.content.chars().take(72).collect();
            Row::new(vec![
                Cell::from(format!("{i:02}")),
                Cell::from(format!("{:?}", m.role)),
                Cell::from(format!("{}", m.content.len())),
                Cell::from(preview.replace('\n', " ")),
            ])
        })
        .collect();
    let msg_table = Table::new(
        msg_rows,
        [
            Constraint::Length(4),
            Constraint::Length(11),
            Constraint::Length(8),
            Constraint::Min(20),
        ],
    )
    .header(Row::new(["#", "Role", "Chars", "Preview"]).style(Style::default().add_modifier(Modifier::BOLD)))
    .block(
        Block::default()
            .title(format!(
                " Transcript (rev {:02}, {} msgs, {} checkpoints) ",
                s.revision,
                s.messages.len(),
                s.checkpoints.len()
            ))
            .borders(Borders::ALL),
    );
    f.render_widget(msg_table, halves[0]);

    let edit_rows: Vec<Row> = s
        .context_edits
        .iter()
        .map(|e| {
            Row::new(vec![
                Cell::from(format!("rev {:02}", e.revision)),
                Cell::from(format!("{} -> {}", e.previous_tokens, e.current_tokens)),
                Cell::from(format!("{}", e.common_prefix_tokens)),
                Cell::from(format!("{}", e.restored_checkpoint_tokens)),
                Cell::from(format!("{}", e.replayed_tokens)),
                Cell::from(format!("{:.1}/{:.1} ms", e.restore_ms, e.replay_ms)),
            ])
        })
        .collect();
    let edit_table = Table::new(
        edit_rows,
        [
            Constraint::Length(8),
            Constraint::Length(16),
            Constraint::Length(10),
            Constraint::Length(10),
            Constraint::Length(10),
            Constraint::Min(14),
        ],
    )
    .header(
        Row::new(["Rev", "Tokens", "Prefix", "Restored", "Replayed", "Rest/Replay"])
            .style(Style::default().add_modifier(Modifier::BOLD)),
    )
    .block(Block::default().title(" Context Edits & Cache Consequences ").borders(Borders::ALL));
    f.render_widget(edit_table, halves[1]);
}

fn draw_shell(f: &mut Frame, area: Rect, s: &UiState) {
    let mut lines = Vec::new();
    for (i, (cmd, res)) in s.shell_history.iter().enumerate() {
        let header = match res {
            Some(r) => format!(
                "#{:02} $ {}  [exit={} {}ms{}]",
                i + 1,
                cmd,
                r.exit_code,
                r.elapsed_ms,
                if r.timed_out { " TIMEOUT" } else { "" }
            ),
            None => format!("#{:02} $ {}  [RUNNING]", i + 1, cmd),
        };
        lines.push(Line::from(Span::styled(
            header,
            Style::default().fg(Color::Magenta).add_modifier(Modifier::BOLD),
        )));
        if let Some(r) = res {
            for l in r.stdout.lines().take(20) {
                lines.push(Line::from(l.to_string()));
            }
            for l in r.stderr.lines().take(10) {
                lines.push(Line::from(Span::styled(l.to_string(), Style::default().fg(Color::Red))));
            }
        }
        lines.push(Line::from(""));
    }
    let p = Paragraph::new(lines)
        .block(Block::default().title(" Shell Execution Log ").borders(Borders::ALL))
        .wrap(Wrap { trim: false })
        .scroll((s.scroll, 0));
    f.render_widget(p, area);
}

fn draw_stats(f: &mut Frame, area: Rect, s: &UiState) {
    let (p50, p95, p99) = percentiles(&s.all_itl_ms);
    let ckpt_bytes: u64 = s.checkpoints.iter().map(|c| c.bytes).sum();
    let rows = vec![
        Row::new(vec!["Model".to_string(), format!("{} ({})", s.info.model_name, s.info.architecture)]),
        Row::new(vec!["Capabilities".to_string(), format!(
            "template={} tools={} thinking={}",
            s.info.has_chat_template, s.info.supports_tools, s.info.supports_thinking
        )]),
        Row::new(vec!["Backend".to_string(), s.info.backend.label().to_string()]),
        Row::new(vec!["GPU".to_string(), s.info.gpu_name.clone()]),
        Row::new(vec!["Cold model load".to_string(), format!("{:.1} ms", s.info.load_time_ms)]),
        Row::new(vec!["Last TTFT".to_string(), format!("{:.1} ms", s.last_metrics.ttft_ms)]),
        Row::new(vec![
            "Last prefill".to_string(),
            format!("{:.1} tok/s ({:.1} ms)", s.last_metrics.prefill_tok_per_s, s.last_metrics.prefill_ms),
        ]),
        Row::new(vec![
            "Last decode".to_string(),
            format!("{:.1} tok/s ({:.1} ms)", s.last_metrics.decode_tok_per_s, s.last_metrics.decode_ms),
        ]),
        Row::new(vec!["ITL p50 / p95 / p99".to_string(), format!("{p50:.2} / {p95:.2} / {p99:.2} ms")]),
        Row::new(vec![
            "Cumulative generated".to_string(),
            format!("{} tokens", s.meter.cumulative_generated_tokens),
        ]),
        Row::new(vec![
            "Cumulative replayed".to_string(),
            format!("{} tokens", s.meter.cumulative_replayed_tokens),
        ]),
        Row::new(vec![
            "Cumulative infer / shell".to_string(),
            format!("{:.2}s / {:.2}s", s.meter.cumulative_infer_ms / 1000.0, s.meter.cumulative_shell_ms / 1000.0),
        ]),
        Row::new(vec![
            "Checkpoints retained".to_string(),
            format!("{} ({:.1} MiB)", s.checkpoints.len(), ckpt_bytes as f64 / (1024.0 * 1024.0)),
        ]),
        Row::new(vec![
            "Process RSS".to_string(),
            format!("{:.1} MiB", s.last_metrics.ram_rss_bytes as f64 / (1024.0 * 1024.0)),
        ]),
    ];
    let table = Table::new(rows, [Constraint::Length(26), Constraint::Min(30)])
        .block(Block::default().title(" Performance & Memory Telemetry ").borders(Borders::ALL));
    f.render_widget(table, area);
}

fn draw_models(f: &mut Frame, area: Rect, s: &UiState) {
    let rows: Vec<Row> = s
        .available_models
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let active = m.path.display().to_string() == s.info.model_path;
            let marker = if i == s.selected_model {
                if active { "▶ *" } else { "▶  " }
            } else if active {
                "  *"
            } else {
                "   "
            };
            let style = if i == s.selected_model {
                Style::default().fg(Color::Black).bg(Color::Cyan).add_modifier(Modifier::BOLD)
            } else if active {
                Style::default().fg(Color::Green)
            } else {
                Style::default()
            };
            Row::new(vec![
                Cell::from(marker),
                Cell::from(m.name.clone()),
                Cell::from(format!("{:.2} GB", m.size_bytes as f64 / 1e9)),
                Cell::from(m.path.display().to_string()),
            ])
            .style(style)
        })
        .collect();

    let table = Table::new(
        rows,
        [
            Constraint::Length(4),
            Constraint::Length(34),
            Constraint::Length(10),
            Constraint::Min(24),
        ],
    )
    .header(
        Row::new(["", "Model", "Size", "Path"]).style(Style::default().add_modifier(Modifier::BOLD)),
    )
    .block(
        Block::default()
            .title(" Local GGUF Models (Up/Down select, Enter switch without restart) ")
            .borders(Borders::ALL),
    );
    f.render_widget(table, area);
}

fn draw_input(f: &mut Frame, area: Rect, s: &UiState) {
    let prompt = if s.busy {
        format!(" [busy — Esc/Ctrl+C to cancel] {}", s.input)
    } else if s.tab == Tab::Models {
        " [Models tab: Up/Down select, Enter load selected model, F1 return to Chat]".to_string()
    } else {
        format!(" > {}", s.input)
    };
    let p = Paragraph::new(prompt).block(Block::default().borders(Borders::ALL));
    f.render_widget(p, area);
}

fn draw_footer(f: &mut Frame, area: Rect, s: &UiState) {
    let tab_style = |t: Tab| {
        if s.tab == t {
            Style::default().fg(Color::Black).bg(Color::Cyan).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(Color::Gray)
        }
    };
    let line = Line::from(vec![
        Span::styled(" F1 Chat ", tab_style(Tab::Chat)),
        Span::raw(" "),
        Span::styled(" F2 Context ", tab_style(Tab::Context)),
        Span::raw(" "),
        Span::styled(" F3 Shell ", tab_style(Tab::Shell)),
        Span::raw(" "),
        Span::styled(" F4 Stats ", tab_style(Tab::Stats)),
        Span::raw(" "),
        Span::styled(" F5 Models ", tab_style(Tab::Models)),
        Span::styled(
            "  Ctrl+A Mode  Ctrl+T Think  Ctrl+E Export  Ctrl+Q Quit",
            Style::default().fg(Color::DarkGray),
        ),
    ]);
    f.render_widget(Paragraph::new(line), area);
}

fn percentiles(vals: &[f64]) -> (f64, f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let at = |q: f64| -> f64 {
        let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    };
    (at(0.50), at(0.95), at(0.99))
}
