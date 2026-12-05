use crate::bash::{BashRequest, BashResult, bash_tool_schema, run_bash};
use crate::meter::{ContextEditEvent, CumulativeMeter, MeterMode};
use crate::session::{SessionStore, TranscriptCheck};
use anyhow::{Result, bail};
use qwen4_core::chat::{ChatMessage, ReasoningEffort, ToolCall, ToolSchema, parse_qwen4_output};
use qwen4_core::engine::{InferenceEngine, SamplingParams, TurnMetrics};
use qwen4_core::tokenizer::Qwen4Tokenizer;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HarnessMode {
    /// Freehand minimal runtime: ~200-word descriptive prompt, single `bash` tool, editable
    /// `transcript.json`, resource meter, no prescribed workflow or auto-compaction.
    Freehand,
    /// Freehand Bash-only ablation without transcript editing.
    FreehandNoEdit,
    /// Credible conventional lightweight agent baseline (Conditions A & C): dedicated file/search/
    /// shell tools, structured prompt, fixed 30s shell timeout, automatic threshold compaction.
    Conventional,
}

#[derive(Debug, Clone)]
pub struct AgentConfig {
    pub harness: HarnessMode,
    pub meter_mode: MeterMode,
    pub reasoning_effort: ReasoningEffort,
    pub preserve_thinking: bool,
    pub sampling: SamplingParams,
    pub max_turns: usize,
    pub task_budget_s: Option<f64>,
    pub max_tool_output_chars: usize,
    pub checkpoint_every_turn: bool,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            harness: HarnessMode::Freehand,
            meter_mode: MeterMode::ComputeAware,
            reasoning_effort: ReasoningEffort::High,
            preserve_thinking: true,
            sampling: SamplingParams::default(),
            max_turns: 40,
            task_budget_s: Some(300.0),
            max_tool_output_chars: 24_000,
            checkpoint_every_turn: true,
        }
    }
}

/// Descriptive ~190-word Freehand runtime prompt (PRD Section 9.1).
/// Explains loop, bash interface, editable transcript, compute meter, and termination without
/// prescribing strategy, workflows, or compaction rules.
pub fn freehand_runtime_prompt(transcript_path: &Path, workspace_dir: &Path, allow_edit: bool) -> String {
    if allow_edit {
        format!(
            "You run inside a minimal local agent loop. Each turn sends this conversation to you, executes any `bash` tool calls you emit, and appends their structured JSON results (stdout, stderr, exit_code, elapsed_ms, timed_out). Nothing else is decided for you.\n\n\
Tool: `bash` runs `bash -lc` in `{ws}`. You choose `timeout_s` within the remaining task budget. For long-running commands, redirect output to a log file and background them.\n\n\
Working memory: your active conversation is stored as JSON in `{tr}` (`{{\"version\":1,\"revision\":N,\"messages\":[...]}}`). The runtime writes it after each turn and checks it before the next inference call. You may inspect or edit `{tr}` using `bash` to trim, summarize, or reorganize context; malformed edits are rejected and the last valid transcript is preserved. Editing earlier messages can invalidate cached inference state and trigger suffix replay.\n\n\
After each turn the runtime appends a compact meter showing active context tokens, reused prefix tokens, replayed tokens, generated tokens, inference time, shell time, and remaining budget.\n\n\
When the task is complete, reply without calling a tool. That reply ends the task.",
            ws = workspace_dir.display(),
            tr = transcript_path.display()
        )
    } else {
        format!(
            "You run inside a minimal local agent loop. Each turn sends this conversation to you, executes any `bash` tool calls you emit, and appends their structured JSON results (stdout, stderr, exit_code, elapsed_ms, timed_out). Nothing else is decided for you.\n\n\
Tool: `bash` runs `bash -lc` in `{ws}`. You choose `timeout_s` within the remaining task budget. For long-running commands, redirect output to a log file and background them.\n\n\
After each turn the runtime appends a compact meter showing active context tokens, reused prefix tokens, replayed tokens, generated tokens, inference time, shell time, and remaining budget.\n\n\
When the task is complete, reply without calling a tool. That reply ends the task.",
            ws = workspace_dir.display()
        )
    }
}

pub fn conventional_system_prompt(workspace_dir: &Path) -> String {
    format!(
        "You are a disciplined software engineering agent working in `{ws}`.\n\
Follow a structured workflow:\n\
1. Inspect the workspace with `list_files` / `search_files` / `read_file` before changing files.\n\
2. Form a short plan before editing.\n\
3. Use `write_file` to apply targeted edits.\n\
4. Use `run_command` (30s timeout) to run tests and verify your changes.\n\
5. Only finish after confirming the task requirements are met. Reply with a concise summary without tool calls when done.",
        ws = workspace_dir.display()
    )
}

pub fn conventional_tool_schemas() -> Vec<ToolSchema> {
    vec![
        ToolSchema {
            name: "read_file".into(),
            description: "Read a UTF-8 file relative to workspace (optional start_line/end_line).".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"}
                },
                "required": ["path"]
            }),
        },
        ToolSchema {
            name: "write_file".into(),
            description: "Write full UTF-8 contents to a file relative to workspace.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"}
                },
                "required": ["path", "content"]
            }),
        },
        ToolSchema {
            name: "search_files".into(),
            description: "Search for a literal substring across files in the workspace.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "path": {"type": "string"}
                },
                "required": ["query"]
            }),
        },
        ToolSchema {
            name: "run_command".into(),
            description: "Run a shell command in the workspace with a fixed 30 second timeout.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "command": {"type": "string"}
                },
                "required": ["command"]
            }),
        },
    ]
}

#[derive(Debug, Clone)]
pub enum AgentEvent {
    TurnStart { turn: usize, revision: u64, prompt_tokens: usize },
    ContextEdited(ContextEditEvent),
    ContextEditRejected { error: String },
    Token { token_id: u32, text: String },
    AssistantMessage { reasoning: String, content: String, tool_calls: Vec<ToolCall> },
    ToolStart { name: String, command: String },
    ToolEnd { name: String, result: BashResult },
    TurnMetrics { turn: usize, metrics: TurnMetrics, meter: CumulativeMeter },
    Finished { status: String, final_reply: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentRunOutcome {
    pub status: String,
    pub final_reply: String,
    pub prompt_system_tokens: usize,
    pub meter: CumulativeMeter,
    pub context_edits: Vec<ContextEditEvent>,
}

pub fn run_agent_task(
    engine: &mut dyn InferenceEngine,
    tokenizer: &Qwen4Tokenizer,
    session: &mut SessionStore,
    task: &str,
    cfg: &AgentConfig,
    cancel: &Arc<AtomicBool>,
    observer: &mut dyn FnMut(AgentEvent),
) -> Result<AgentRunOutcome> {
    run_agent_task_universal(engine, Some(tokenizer), session, task, cfg, cancel, observer)
}

fn encode_messages_with_engine(
    engine: &mut dyn InferenceEngine,
    fallback_tok: Option<&Qwen4Tokenizer>,
    messages: &[ChatMessage],
    tools: &[ToolSchema],
    effort: ReasoningEffort,
    preserve_thinking: bool,
    add_generation_prompt: bool,
) -> Result<Vec<u32>> {
    if let Some(fmt) = engine.format_chat(
        messages,
        tools,
        effort,
        preserve_thinking,
        add_generation_prompt,
    )? {
        if add_generation_prompt {
            engine.set_stop_strings(fmt.additional_stops);
        }
        return Ok(fmt.tokens);
    }
    let tok = fallback_tok.ok_or_else(|| {
        anyhow::anyhow!("backend does not support format_chat and no fallback tokenizer was provided")
    })?;
    tok.encode_chat(messages, tools, effort, preserve_thinking, add_generation_prompt)
}

fn count_text_tokens(
    engine: &mut dyn InferenceEngine,
    fallback_tok: Option<&Qwen4Tokenizer>,
    text: &str,
) -> Result<usize> {
    if let Some(ids) = engine.tokenize_text(text, false)? {
        return Ok(ids.len());
    }
    if let Some(tok) = fallback_tok {
        return Ok(tok.encode_ordinary(text)?.len());
    }
    Ok(text.split_whitespace().count())
}

pub fn run_agent_task_universal(
    engine: &mut dyn InferenceEngine,
    fallback_tok: Option<&Qwen4Tokenizer>,
    session: &mut SessionStore,
    task: &str,
    cfg: &AgentConfig,
    cancel: &Arc<AtomicBool>,
    observer: &mut dyn FnMut(AgentEvent),
) -> Result<AgentRunOutcome> {
    let tools: Vec<ToolSchema> = match cfg.harness {
        HarnessMode::Freehand | HarnessMode::FreehandNoEdit => vec![bash_tool_schema()],
        HarnessMode::Conventional => conventional_tool_schemas(),
    };

    let sys_prompt = match cfg.harness {
        HarnessMode::Freehand => {
            freehand_runtime_prompt(&session.transcript_path, &session.workspace_dir, true)
        }
        HarnessMode::FreehandNoEdit => {
            freehand_runtime_prompt(&session.transcript_path, &session.workspace_dir, false)
        }
        HarnessMode::Conventional => conventional_system_prompt(&session.workspace_dir),
    };

    let prompt_system_tokens = count_text_tokens(engine, fallback_tok, &sys_prompt)?;

    if session.messages().is_empty() {
        session.push_message(ChatMessage::system(sys_prompt))?;
        session.push_message(ChatMessage::user(task))?;
    } else if !task.is_empty() {
        session.push_message(ChatMessage::user(task))?;
    }

    let info = engine.info();
    let mut meter = CumulativeMeter {
        context_limit: info.context_limit,
        task_budget_s: cfg.task_budget_s,
        ..Default::default()
    };
    let mut context_edits = Vec::new();
    let wall_t0 = Instant::now();

    session.append_event(&json!({
        "event": "task_start",
        "backend": info.backend.label(),
        "harness": cfg.harness,
        "meter_mode": cfg.meter_mode,
        "cache_policy": info.cache_policy,
        "checkpoint_budget_bytes": info.checkpoint_budget_bytes,
        "load_time_ms": info.load_time_ms,
        "prompt_system_tokens": prompt_system_tokens,
        "task": task,
    }))?;

    let record_checkpoint = |engine: &dyn InferenceEngine,
                             meter: &mut CumulativeMeter,
                             ck: Option<qwen4_core::engine::CheckpointSummary>| {
        if let Some(summary) = ck {
            meter.checkpoint_saves += 1;
            meter.checkpoint_evictions += summary.evicted_count;
            meter.cumulative_checkpoint_save_ms += summary.save_ms;
            // Every checkpoint save (including unused checkpoints) is billed to total inference expenditure.
            meter.cumulative_infer_ms += summary.save_ms;
            let retained_bytes: u64 = engine.list_checkpoints().iter().map(|c| c.bytes).sum();
            if retained_bytes > meter.peak_checkpoint_bytes {
                meter.peak_checkpoint_bytes = retained_bytes;
            }
        }
    };

    let mut last_tokens: Vec<u32> = Vec::new();

    for turn in 1..=cfg.max_turns {
        if cancel.load(Ordering::Relaxed) {
            let status = "cancelled".to_string();
            observer(AgentEvent::Finished {
                status: status.clone(),
                final_reply: String::new(),
            });
            return Ok(AgentRunOutcome {
                status,
                final_reply: String::new(),
                prompt_system_tokens,
                meter,
                context_edits,
            });
        }

        meter.elapsed_wall_s = wall_t0.elapsed().as_secs_f64();
        if let Some(budget) = cfg.task_budget_s {
            if meter.elapsed_wall_s >= budget {
                let status = "budget_exhausted".to_string();
                observer(AgentEvent::Finished {
                    status: status.clone(),
                    final_reply: String::new(),
                });
                return Ok(AgentRunOutcome {
                    status,
                    final_reply: String::new(),
                    prompt_system_tokens,
                    meter,
                    context_edits,
                });
            }
        }

        // Step 1: Transactional edit detection at generation boundary (Freehand mode)
        let mut pending_edit_reconcile = false;
        if cfg.harness == HarnessMode::Freehand {
            match session.check_for_external_edit()? {
                TranscriptCheck::Unchanged => {}
                TranscriptCheck::Edited { proposed, .. } => {
                    session.commit(proposed)?;
                    pending_edit_reconcile = true;
                }
                TranscriptCheck::Rejected { error } => {
                    observer(AgentEvent::ContextEditRejected {
                        error: error.clone(),
                    });
                    session.append_event(&json!({
                        "event": "context_edit_rejected",
                        "turn": turn,
                        "error": error,
                    }))?;
                    session.push_message(ChatMessage::user(format!(
                        "[runtime] context edit rejected: {error}"
                    )))?;
                }
            }
        }

        // Conventional baseline automatic threshold compaction at 75% context window
        if cfg.harness == HarnessMode::Conventional {
            let cur_toks = encode_messages_with_engine(
                engine,
                fallback_tok,
                session.messages(),
                &tools,
                cfg.reasoning_effort,
                cfg.preserve_thinking,
                true,
            )?;
            if cur_toks.len() * 4 >= info.context_limit * 3 && session.messages().len() > 6 {
                let mut doc = session.transcript().clone();
                let keep_head = 2usize; // system + initial task
                let keep_tail = 4usize;
                if doc.messages.len() > keep_head + keep_tail {
                    let drop_end = doc.messages.len() - keep_tail;
                    let summary = format!(
                        "[auto-compacted {} intermediate turns to stay within context window]",
                        drop_end - keep_head
                    );
                    let mut compacted = Vec::new();
                    compacted.extend_from_slice(&doc.messages[..keep_head]);
                    compacted.push(ChatMessage::user(summary));
                    compacted.extend_from_slice(&doc.messages[drop_end..]);
                    doc.messages = compacted;
                    session.commit(doc)?;
                    pending_edit_reconcile = true;
                }
            }
        }

        // Step 2: Apply exact model-native chat template + tokenizer (delegated to engine)
        let prompt_tokens = encode_messages_with_engine(
            engine,
            fallback_tok,
            session.messages(),
            &tools,
            cfg.reasoning_effort,
            cfg.preserve_thinking,
            true,
        )?;

        if prompt_tokens.len() >= info.context_limit {
            let status = "context_full".to_string();
            observer(AgentEvent::Finished {
                status: status.clone(),
                final_reply: String::new(),
            });
            return Ok(AgentRunOutcome {
                status,
                final_reply: String::new(),
                prompt_system_tokens,
                meter,
                context_edits,
            });
        }

        observer(AgentEvent::TurnStart {
            turn,
            revision: session.revision(),
            prompt_tokens: prompt_tokens.len(),
        });

        // Save boundary checkpoint only when CheckpointAware policy is active so OrdinaryPrefix
        // (Condition D) incurs zero checkpointing overhead.
        let use_checkpoints = cfg.checkpoint_every_turn
            && engine.info().cache_policy == qwen4_core::engine::CachePolicy::CheckpointAware;
        let mut boundary_rec: Option<qwen4_core::engine::ReconcileReport> = None;
        if use_checkpoints {
            let boundary_toks = encode_messages_with_engine(
                engine,
                fallback_tok,
                session.messages(),
                &tools,
                cfg.reasoning_effort,
                cfg.preserve_thinking,
                false,
            )?;
            if boundary_toks.len() < info.context_limit {
                let rec = engine.reconcile_and_prefill(&boundary_toks)?;
                if let Ok(ck) = engine.save_checkpoint(&format!("turn_{turn}_boundary")) {
                    record_checkpoint(engine, &mut meter, ck);
                }
                boundary_rec = Some(rec);
            }
        }

        // Step 3: Reconcile inference state & generate
        let mut gen_res = engine.generate(&prompt_tokens, &cfg.sampling, cancel, &mut |id, piece| {
            observer(AgentEvent::Token {
                token_id: id,
                text: piece.to_string(),
            });
        })?;
        if let Some(brec) = boundary_rec {
            gen_res.reconcile.previous_tokens = brec.previous_tokens;
            gen_res.reconcile.common_prefix_tokens = brec.common_prefix_tokens;
            gen_res.reconcile.restored_checkpoint_tokens = brec.restored_checkpoint_tokens;
            gen_res.reconcile.checkpoint_hit = brec.checkpoint_hit;
            gen_res.reconcile.fresh_prefill = brec.fresh_prefill;
            gen_res.reconcile.replayed_tokens += brec.replayed_tokens;
            gen_res.reconcile.restore_ms += brec.restore_ms;
            gen_res.reconcile.replay_ms += brec.replay_ms;
            gen_res.metrics.cached_prefix_tokens = brec.restored_checkpoint_tokens;
            gen_res.metrics.replayed_tokens = gen_res.reconcile.replayed_tokens;
            gen_res.metrics.newly_prefilled_tokens += brec.replayed_tokens;
            gen_res.metrics.restore_ms += brec.restore_ms;
            gen_res.metrics.prefill_ms += brec.replay_ms;
        }

        if pending_edit_reconcile {
            let edit_ev = ContextEditEvent::from_reconcile(session.revision(), &gen_res.reconcile);
            meter.context_edit_count += 1;
            session.append_event(&serde_json::to_value(&edit_ev)?)?;
            observer(AgentEvent::ContextEdited(edit_ev.clone()));
            context_edits.push(edit_ev);
        }

        // Update meter from measured inference telemetry
        meter.turn = turn;
        meter.active_context_tokens = prompt_tokens.len() + gen_res.metrics.generated_tokens;
        meter.newly_processed_tokens = gen_res.metrics.newly_prefilled_tokens;
        meter.reused_prefix_tokens = gen_res.metrics.cached_prefix_tokens;
        meter.replayed_tokens = gen_res.metrics.replayed_tokens;
        meter.cumulative_generated_tokens += gen_res.metrics.generated_tokens;
        meter.cumulative_prefill_tokens += gen_res.metrics.newly_prefilled_tokens;
        meter.cumulative_replayed_tokens += gen_res.metrics.replayed_tokens;
        meter.cumulative_cached_prefix_tokens += gen_res.metrics.cached_prefix_tokens;
        meter.cumulative_checkpoint_restore_ms += gen_res.metrics.restore_ms;
        meter.cumulative_ipc_overhead_ms += gen_res.metrics.ipc_overhead_ms;
        meter.cumulative_infer_ms += gen_res.metrics.prefill_ms + gen_res.metrics.decode_ms + gen_res.metrics.restore_ms;
        meter.elapsed_wall_s = wall_t0.elapsed().as_secs_f64();

        session.append_metric(&json!({
            "turn": turn,
            "revision": session.revision(),
            "metrics": gen_res.metrics,
            "reconcile": gen_res.reconcile,
            "meter": meter,
        }))?;

        // Step 4: Parse model-native reasoning & tool calls (via upstream llama.cpp or fallback)
        let parsed_res = match engine.parse_chat_output(
            &gen_res.text,
            &gen_res.generated_token_ids,
            cfg.reasoning_effort,
        ) {
            Ok(Some(p)) => Ok(p),
            Ok(None) => parse_qwen4_output(&gen_res.text, cfg.reasoning_effort),
            Err(e) => Err(e),
        };
        let parsed = match parsed_res {
            Ok(p) => p,
            Err(parse_err) => {
                // Recoverable structured error for malformed tool calls (PRD Section 9.3)
                session.push_message(ChatMessage::assistant(gen_res.text.clone(), None, Vec::new()))?;
                let err_msg = format!("[runtime] malformed tool call: {parse_err}");
                session.push_message(ChatMessage::user(err_msg.clone()))?;
                session.append_event(&json!({
                    "event": "tool_parse_error",
                    "turn": turn,
                    "error": parse_err.to_string(),
                }))?;
                observer(AgentEvent::TurnMetrics {
                    turn,
                    metrics: gen_res.metrics,
                    meter: meter.clone(),
                });
                continue;
            }
        };

        observer(AgentEvent::AssistantMessage {
            reasoning: parsed.reasoning.clone(),
            content: parsed.content.clone(),
            tool_calls: parsed.tool_calls.clone(),
        });

        session.push_message(ChatMessage::assistant(
            parsed.content.clone(),
            if parsed.reasoning.is_empty() {
                None
            } else {
                Some(parsed.reasoning.clone())
            },
            parsed.tool_calls.clone(),
        ))?;

        // Save natural boundary checkpoint after assistant generation (CheckpointAware only)
        if use_checkpoints {
            if let Ok(ck) = engine.save_checkpoint(&format!("turn_{turn}_assistant")) {
                record_checkpoint(engine, &mut meter, ck);
            }
        }

        // Response without tool calls terminates the agent task (PRD Section 9.3)
        if parsed.tool_calls.is_empty() {
            observer(AgentEvent::TurnMetrics {
                turn,
                metrics: gen_res.metrics,
                meter: meter.clone(),
            });
            let status = "completed".to_string();
            session.append_event(&json!({
                "event": "task_finish",
                "status": status,
                "turns": turn,
                "meter": meter,
            }))?;
            observer(AgentEvent::Finished {
                status: status.clone(),
                final_reply: parsed.content.clone(),
            });
            return Ok(AgentRunOutcome {
                status,
                final_reply: parsed.content,
                prompt_system_tokens,
                meter,
                context_edits,
            });
        }

        // Step 5: Execute tool calls
        let mut last_edit_note: Option<String> = None;
        for tc in &parsed.tool_calls {
            meter.tool_call_count += 1;
            let rem_budget = meter.remaining_budget_s().map(|s| s.ceil() as u64);
            let res = execute_tool_call(
                tc,
                cfg.harness,
                &session.workspace_dir,
                &session.session_dir,
                &session.transcript_path,
                rem_budget,
                cfg.max_tool_output_chars,
                cancel,
                observer,
            )?;

            meter.cumulative_shell_ms += res.elapsed_ms as f64;
            meter.elapsed_wall_s = wall_t0.elapsed().as_secs_f64();

            session.append_event(&json!({
                "event": "tool_result",
                "turn": turn,
                "tool": tc.name,
                "exit_code": res.exit_code,
                "elapsed_ms": res.elapsed_ms,
                "timed_out": res.timed_out,
            }))?;

            // Check if the bash command edited `transcript.json` mid-turn (Freehand semantics!)
            if cfg.harness == HarnessMode::Freehand {
                match session.check_for_external_edit()? {
                    TranscriptCheck::Unchanged => {}
                    TranscriptCheck::Edited { proposed, .. } => {
                        session.commit(proposed)?;
                        // Reconcile immediately to measure exact replay cost for this edit
                        let new_toks = encode_messages_with_engine(
                            engine,
                            fallback_tok,
                            session.messages(),
                            &tools,
                            cfg.reasoning_effort,
                            cfg.preserve_thinking,
                            false,
                        )?;
                        let rec = engine.reconcile_and_prefill(&new_toks)?;
                        let edit_ev = ContextEditEvent::from_reconcile(session.revision(), &rec);
                        meter.context_edit_count += 1;
                        meter.cumulative_checkpoint_restore_ms += rec.restore_ms;
                        meter.cumulative_replayed_tokens += rec.replayed_tokens;
                        meter.cumulative_prefill_tokens += rec.replayed_tokens;
                        meter.cumulative_infer_ms += rec.restore_ms + rec.replay_ms;
                        if cfg.meter_mode == MeterMode::ComputeAware {
                            last_edit_note = Some(serde_json::to_string(&edit_ev)?);
                        }
                        session.append_event(&serde_json::to_value(&edit_ev)?)?;
                        observer(AgentEvent::ContextEdited(edit_ev.clone()));
                        context_edits.push(edit_ev);
                    }
                    TranscriptCheck::Rejected { error } => {
                        observer(AgentEvent::ContextEditRejected {
                            error: error.clone(),
                        });
                        last_edit_note = Some(format!("[runtime] context edit rejected: {error}"));
                    }
                }
            }

            let mut tool_payload = serde_json::to_string(&json!({
                "stdout": res.stdout,
                "stderr": res.stderr,
                "exit_code": res.exit_code,
                "elapsed_ms": res.elapsed_ms,
                "timed_out": res.timed_out,
            }))?;

            if let Some(note) = last_edit_note.take() {
                tool_payload.push('\n');
                tool_payload.push_str(&note);
            }

            if let Some(footer) = meter.format_footer(cfg.meter_mode) {
                tool_payload.push('\n');
                tool_payload.push_str(&footer);
            }

            session.push_message(ChatMessage::tool(tool_payload, tc.id.clone()))?;
        }

        // Save natural boundary checkpoint after tool results are appended (CheckpointAware only)
        if use_checkpoints {
            let next_toks = encode_messages_with_engine(
                engine,
                fallback_tok,
                session.messages(),
                &tools,
                cfg.reasoning_effort,
                cfg.preserve_thinking,
                false,
            )?;
            if next_toks.len() < info.context_limit {
                if let Ok(rec) = engine.reconcile_and_prefill(&next_toks) {
                    meter.cumulative_checkpoint_restore_ms += rec.restore_ms;
                    meter.cumulative_replayed_tokens += rec.replayed_tokens;
                    meter.cumulative_prefill_tokens += rec.replayed_tokens;
                    meter.cumulative_infer_ms += rec.restore_ms + rec.replay_ms;
                }
                if let Ok(ck) = engine.save_checkpoint(&format!("turn_{turn}_post_tool")) {
                    record_checkpoint(engine, &mut meter, ck);
                }
            }
            last_tokens = next_toks;
        } else {
            last_tokens = prompt_tokens;
        }

        // Persist updated end-of-turn meter snapshot (includes post-tool prefill & checkpoint saves)
        meter.elapsed_wall_s = wall_t0.elapsed().as_secs_f64();
        session.append_metric(&json!({
            "turn": turn,
            "phase": "post_tool",
            "revision": session.revision(),
            "meter": meter,
        }))?;

        observer(AgentEvent::TurnMetrics {
            turn,
            metrics: gen_res.metrics,
            meter: meter.clone(),
        });
    }

    let _ = last_tokens;
    let status = "max_turns_reached".to_string();
    observer(AgentEvent::Finished {
        status: status.clone(),
        final_reply: String::new(),
    });
    Ok(AgentRunOutcome {
        status,
        final_reply: String::new(),
        prompt_system_tokens,
        meter,
        context_edits,
    })
}

#[allow(clippy::too_many_arguments)]
fn execute_tool_call(
    tc: &ToolCall,
    harness: HarnessMode,
    workspace_dir: &Path,
    session_dir: &Path,
    transcript_path: &Path,
    remaining_budget_s: Option<u64>,
    max_output_chars: usize,
    cancel: &Arc<AtomicBool>,
    observer: &mut dyn FnMut(AgentEvent),
) -> Result<BashResult> {
    match (harness, tc.name.as_str()) {
        (HarnessMode::Freehand | HarnessMode::FreehandNoEdit, "bash") => {
            let cmd = tc
                .arguments
                .get("command")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let timeout_s = tc.arguments.get("timeout_s").and_then(Value::as_u64);
            observer(AgentEvent::ToolStart {
                name: "bash".into(),
                command: cmd.clone(),
            });
            let res = run_bash(
                &BashRequest {
                    command: cmd,
                    timeout_s,
                },
                workspace_dir,
                session_dir,
                transcript_path,
                remaining_budget_s,
                max_output_chars,
                cancel,
            )?;
            observer(AgentEvent::ToolEnd {
                name: "bash".into(),
                result: res.clone(),
            });
            Ok(res)
        }
        (HarnessMode::Conventional, "run_command") => {
            let cmd = tc
                .arguments
                .get("command")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            observer(AgentEvent::ToolStart {
                name: "run_command".into(),
                command: cmd.clone(),
            });
            // Fixed 30s timeout per conventional baseline
            let res = run_bash(
                &BashRequest {
                    command: cmd,
                    timeout_s: Some(30),
                },
                workspace_dir,
                session_dir,
                transcript_path,
                remaining_budget_s,
                max_output_chars,
                cancel,
            )?;
            observer(AgentEvent::ToolEnd {
                name: "run_command".into(),
                result: res.clone(),
            });
            Ok(res)
        }
        (HarnessMode::Conventional, "read_file") => {
            let rel = tc.arguments.get("path").and_then(Value::as_str).unwrap_or("");
            let start = tc.arguments.get("start_line").and_then(Value::as_u64).unwrap_or(1) as usize;
            let end = tc.arguments.get("end_line").and_then(Value::as_u64).map(|v| v as usize);
            let t0 = Instant::now();
            observer(AgentEvent::ToolStart {
                name: "read_file".into(),
                command: rel.to_string(),
            });
            let res = match resolve_workspace_path(workspace_dir, rel, false)
                .and_then(|target| std::fs::read_to_string(&target).map_err(anyhow::Error::from))
            {
                Ok(content) => {
                    let lines: Vec<&str> = content.lines().collect();
                    let s = start.saturating_sub(1).min(lines.len());
                    let e = end.unwrap_or(lines.len()).min(lines.len());
                    let slice = lines[s..e].join("\n");
                    BashResult {
                        stdout: slice,
                        stderr: String::new(),
                        exit_code: 0,
                        elapsed_ms: t0.elapsed().as_millis() as u64,
                        timed_out: false,
                        cancelled: false,
                        truncated: false,
                        full_output_path: None,
                    }
                }
                Err(e) => BashResult {
                    stdout: String::new(),
                    stderr: format!("read_file error: {e}"),
                    exit_code: 1,
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    timed_out: false,
                    cancelled: false,
                    truncated: false,
                    full_output_path: None,
                },
            };
            observer(AgentEvent::ToolEnd {
                name: "read_file".into(),
                result: res.clone(),
            });
            Ok(res)
        }
        (HarnessMode::Conventional, "write_file") => {
            let rel = tc.arguments.get("path").and_then(Value::as_str).unwrap_or("");
            let content = tc.arguments.get("content").and_then(Value::as_str).unwrap_or("");
            let t0 = Instant::now();
            observer(AgentEvent::ToolStart {
                name: "write_file".into(),
                command: rel.to_string(),
            });
            let res = (|| -> Result<BashResult> {
                let target = resolve_workspace_path(workspace_dir, rel, true)?;
                if let Some(p) = target.parent() {
                    std::fs::create_dir_all(p)?;
                }
                std::fs::write(&target, content)?;
                Ok(BashResult {
                    stdout: format!("wrote {} bytes to {rel}", content.len()),
                    stderr: String::new(),
                    exit_code: 0,
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    timed_out: false,
                    cancelled: false,
                    truncated: false,
                    full_output_path: None,
                })
            })()
            .unwrap_or_else(|e| BashResult {
                stdout: String::new(),
                stderr: format!("write_file error: {e}"),
                exit_code: 1,
                elapsed_ms: t0.elapsed().as_millis() as u64,
                timed_out: false,
                cancelled: false,
                truncated: false,
                full_output_path: None,
            });
            observer(AgentEvent::ToolEnd {
                name: "write_file".into(),
                result: res.clone(),
            });
            Ok(res)
        }
        (HarnessMode::Conventional, "search_files") => {
            let query = tc.arguments.get("query").and_then(Value::as_str).unwrap_or("");
            let sub = tc.arguments.get("path").and_then(Value::as_str).unwrap_or(".");
            let cmd = format!(
                "grep -rn --fixed-strings -- {} {}",
                shell_escape(query),
                shell_escape(sub)
            );
            observer(AgentEvent::ToolStart {
                name: "search_files".into(),
                command: query.to_string(),
            });
            let res = run_bash(
                &BashRequest {
                    command: cmd,
                    timeout_s: Some(30),
                },
                workspace_dir,
                session_dir,
                transcript_path,
                remaining_budget_s,
                max_output_chars,
                cancel,
            )?;
            observer(AgentEvent::ToolEnd {
                name: "search_files".into(),
                result: res.clone(),
            });
            Ok(res)
        }
        (_, unknown) => bail!("unsupported tool '{unknown}' for harness {:?}", harness),
    }
}

fn resolve_workspace_path(workspace_dir: &Path, rel: &str, allow_missing: bool) -> Result<std::path::PathBuf> {
    use std::path::Component;
    let p = Path::new(rel);
    if p.is_absolute() {
        anyhow::bail!("path escapes workspace: absolute path '{rel}' is forbidden");
    }
    for comp in p.components() {
        if matches!(comp, Component::ParentDir | Component::RootDir | Component::Prefix(_)) {
            anyhow::bail!("path escapes workspace: '{rel}'");
        }
    }
    let ws_canon = std::fs::canonicalize(workspace_dir)?;
    let candidate = ws_canon.join(p);
    if candidate.exists() {
        let resolved = std::fs::canonicalize(&candidate)?;
        if !resolved.starts_with(&ws_canon) {
            anyhow::bail!("symlink escapes workspace: '{rel}'");
        }
        return Ok(resolved);
    }
    if !allow_missing {
        anyhow::bail!("file not found in workspace: '{rel}'");
    }
    // Ensure nearest existing ancestor stays inside workspace
    let mut anc = candidate.parent();
    while let Some(a) = anc {
        if a.exists() {
            let resolved = std::fs::canonicalize(a)?;
            if !resolved.starts_with(&ws_canon) {
                anyhow::bail!("parent symlink escapes workspace: '{rel}'");
            }
            break;
        }
        anc = a.parent();
    }
    Ok(candidate)
}

fn shell_escape(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}
