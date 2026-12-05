use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use qwen4_agent::harness::{AgentConfig, AgentEvent, HarnessMode, run_agent_task_universal};
use qwen4_agent::meter::MeterMode;
use qwen4_agent::session::SessionStore;
use qwen4_core::chat::{ChatMessage, ReasoningEffort, parse_qwen4_output};
use qwen4_core::engine::{CachePolicy, InferenceEngine, SamplingParams, query_gpu_memory};
use qwen4_core::gguf::GgufModel;
use qwen4_core::llama_ref::LlamaRefEngine;
use qwen4_core::native::NativeCudaEngine;
use qwen4_core::sampler::compare_logits;
use qwen4_core::tokenizer::Qwen4Tokenizer;
use qwen4_tui::{DiscoveredModel, ModelSwitchFn, TuiOptions, WorkspaceMode, run_tui_universal};
use serde_json::{Value, json};
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliBackend {
    /// Default persistent llama.cpp stdio worker backend (model-agnostic)
    LlamaRef,
    /// Experimental Rust-native CUDA/Blackwell backend (Qwen4-35B-A3B only)
    NativeCuda,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliEffort {
    Xhigh,
    High,
    Low,
    Off,
}

impl From<CliEffort> for ReasoningEffort {
    fn from(v: CliEffort) -> Self {
        match v {
            CliEffort::Xhigh => Self::Xhigh,
            CliEffort::High => Self::High,
            CliEffort::Low => Self::Low,
            CliEffort::Off => Self::Off,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliHarness {
    Freehand,
    FreehandNoEdit,
    Conventional,
}

impl From<CliHarness> for HarnessMode {
    fn from(v: CliHarness) -> Self {
        match v {
            CliHarness::Freehand => Self::Freehand,
            CliHarness::FreehandNoEdit => Self::FreehandNoEdit,
            CliHarness::Conventional => Self::Conventional,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliCachePolicy {
    FreshPrefill,
    OrdinaryPrefix,
    CheckpointAware,
}

impl From<CliCachePolicy> for CachePolicy {
    fn from(v: CliCachePolicy) -> Self {
        match v {
            CliCachePolicy::FreshPrefill => Self::FreshPrefill,
            CliCachePolicy::OrdinaryPrefix => Self::OrdinaryPrefix,
            CliCachePolicy::CheckpointAware => Self::CheckpointAware,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliMeter {
    Basic,
    ComputeAware,
    Off,
}

impl From<CliMeter> for MeterMode {
    fn from(v: CliMeter) -> Self {
        match v {
            CliMeter::Basic => Self::Basic,
            CliMeter::ComputeAware => Self::ComputeAware,
            CliMeter::Off => Self::Off,
        }
    }
}

#[derive(Parser)]
#[command(
    name = "rt",
    version,
    about = "Minimal, model-agnostic local inference & Bash agent runtime"
)]
struct Cli {
    /// Model path, local alias, or directory containing a GGUF checkpoint
    #[arg(short = 'm', long, global = true)]
    model: Option<String>,

    /// Execution backend (default: persistent llama-ref; experimental: native-cuda)
    #[arg(long, value_enum, default_value = "llama-ref", global = true)]
    backend: CliBackend,

    /// Context window size
    #[arg(short = 'c', long, default_value_t = 32768, global = true)]
    ctx: usize,

    /// Checkpoint memory budget in MiB
    #[arg(long, default_value_t = 2048, global = true)]
    ckpt_budget_mb: u64,

    /// Cache / checkpoint reconciliation policy (default: ordinary-prefix)
    #[arg(long, value_enum, default_value = "ordinary-prefix", global = true)]
    cache_policy: CliCachePolicy,

    /// Reasoning effort (used by models whose chat template supports thinking/effort)
    #[arg(long, value_enum, default_value = "high", global = true)]
    effort: CliEffort,

    /// Explicit chat template name or Jinja override passed to llama.cpp
    #[arg(long, global = true)]
    chat_template: Option<String>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Download and SHA-256 verify a GGUF model from Hugging Face
    Pull {
        /// Hugging Face repository ID (e.g. bartowski/Meta-Llama-3.1-8B-Instruct-GGUF)
        repo: String,
        /// Quantization tag filter (default: Q4_K_M)
        #[arg(long, default_value = "Q4_K_M")]
        quant: String,
        /// Explicit GGUF filename in the repository (overrides --quant)
        #[arg(long)]
        file: Option<String>,
        /// Destination root models directory (default: $RT_MODELS_DIR or ~/models)
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Re-download even if an identical verified file exists
        #[arg(long)]
        force: bool,
        #[arg(long)]
        json: bool,
    },
    /// List discovered local GGUF models
    Models {
        #[arg(long)]
        json: bool,
    },
    /// Inspect GGUF metadata, architecture params, and memory estimate for any model
    Inspect {
        model: String,
        #[arg(long)]
        json: bool,
    },
    /// Interactive single/multi-turn chat (no shell access)
    Chat {
        /// Optional positional model path or alias
        model: Option<String>,
        #[arg(long)]
        session: Option<PathBuf>,
        #[arg(long, default_value_t = 1024)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
    },
    /// Run the minimal Bash (or ablation) agent loop
    Agent {
        /// Optional positional model path or alias
        model: Option<String>,
        #[arg(long, default_value = ".")]
        workspace: PathBuf,
        #[arg(long)]
        session: Option<PathBuf>,
        #[arg(long)]
        task: Option<String>,
        #[arg(long, value_enum, default_value = "freehand-no-edit")]
        harness: CliHarness,
        #[arg(long, value_enum, default_value = "basic")]
        meter: CliMeter,
        #[arg(long, default_value_t = 30)]
        max_turns: usize,
        #[arg(long, default_value_t = 300.0)]
        budget_s: f64,
        #[arg(long, default_value_t = 0.7)]
        temperature: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        json: bool,
    },
    /// Single-shot generation reading prompt from --stdin or --prompt
    Run {
        /// Optional positional model path or alias
        model: Option<String>,
        #[arg(long)]
        stdin: bool,
        #[arg(long)]
        prompt: Option<String>,
        #[arg(long, default_value_t = 512)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        json: bool,
    },
    /// Persistent resident-weight JSONL worker (versioned protocol, zero HTTP)
    Worker {
        /// Optional positional model path or alias
        model: Option<String>,
        #[arg(long)]
        jsonl: bool,
    },
    /// Controlled inference performance benchmark
    Bench {
        /// Optional positional model path or alias
        model: Option<String>,
        #[arg(long)]
        json: bool,
        #[arg(long, default_value_t = 64)]
        gen_tokens: usize,
        #[arg(long, default_value_t = 1)]
        reps: usize,
        #[arg(long, value_delimiter = ',', default_values_t = vec![128, 512, 2048, 8192])]
        prompt_lens: Vec<usize>,
    },
    /// Run evaluation suites: fidelity or context
    Eval {
        #[arg(long)]
        suite: String,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Environment, GPU, shared-library, and model diagnostics
    Doctor {
        #[arg(long)]
        json: bool,
    },
}

fn models_root_dir() -> PathBuf {
    if let Ok(p) = std::env::var("RT_MODELS_DIR") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join("models")
}

fn total_checkpoint_bytes(shard1: &Path) -> u64 {
    let fname = shard1
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    if let Some((prefix, _)) = fname.split_once("-00001-of-") {
        if let Some(parent) = shard1.parent() {
            if let Ok(rd) = std::fs::read_dir(parent) {
                let mut sum = 0u64;
                for e in rd.flatten() {
                    let p = e.path();
                    if let Some(n) = p.file_name().and_then(|s| s.to_str()) {
                        if n.starts_with(prefix) && n.contains("-of-") && n.ends_with(".gguf") {
                            sum += std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                        }
                    }
                }
                if sum > 0 {
                    return sum;
                }
            }
        }
    }
    std::fs::metadata(shard1).map(|m| m.len()).unwrap_or(0)
}

fn discover_local_models() -> Vec<DiscoveredModel> {
    let root = models_root_dir();
    let mut found = Vec::new();
    let mut stack = vec![root];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                if name.ends_with(".gguf") && (!name.contains("-of-") || name.contains("-00001-of-")) {
                    let alias = name
                        .trim_end_matches(".gguf")
                        .trim_end_matches("-00001-of-00002")
                        .trim_end_matches("-00001-of-00003")
                        .trim_end_matches("-00001-of-00004")
                        .to_string();
                    found.push(DiscoveredModel {
                        name: alias,
                        size_bytes: total_checkpoint_bytes(&p),
                        path: p,
                    });
                }
            }
        }
    }
    found.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    found
}

fn default_model_path() -> Option<PathBuf> {
    for var in ["RT_MODEL_PATH", "QWEN4_MODEL_PATH"] {
        if let Ok(p) = std::env::var(var) {
            let pb = PathBuf::from(p);
            if pb.is_file() {
                return Some(pb);
            }
        }
    }
    let discovered = discover_local_models();
    // Prefer Qwen4 flagship if present, else first discovered local GGUF
    if let Some(q) = discovered
        .iter()
        .find(|m| m.name.to_ascii_lowercase().contains("qwen4"))
    {
        return Some(q.path.clone());
    }
    discovered.into_iter().next().map(|m| m.path)
}

fn resolve_model_spec(positional: Option<&str>, global_flag: Option<&str>) -> Result<PathBuf> {
    let spec = positional.or(global_flag);
    let Some(raw) = spec else {
        return default_model_path().context(
            "no model supplied and no local GGUF models found in ~/models (run `rt pull <hf-repo>` or pass `-m <path>`)",
        );
    };
    let pb = PathBuf::from(raw);
    if pb.is_file() {
        return Ok(pb);
    }
    if pb.is_dir() {
        if let Ok(rd) = std::fs::read_dir(&pb) {
            let mut cands: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|s| s.to_str())
                        .map(|n| n.ends_with(".gguf") && (!n.contains("-of-") || n.contains("-00001-of-")))
                        .unwrap_or(false)
                })
                .collect();
            cands.sort();
            if let Some(first) = cands.into_iter().next() {
                return Ok(first);
            }
        }
    }
    // Match against discovered local models by exact alias, folder name, or case-insensitive substring
    let needle = raw.to_ascii_lowercase();
    let needle_repo = needle.rsplit('/').next().unwrap_or(&needle);
    let local = discover_local_models();
    if let Some(exact) = local.iter().find(|m| m.name.to_ascii_lowercase() == needle) {
        return Ok(exact.path.clone());
    }
    let matches: Vec<&DiscoveredModel> = local
        .iter()
        .filter(|m| {
            let low_name = m.name.to_ascii_lowercase();
            let low_path = m.path.display().to_string().to_ascii_lowercase();
            low_name.contains(&needle) || low_path.contains(&needle) || low_path.contains(needle_repo)
        })
        .collect();
    match matches.len() {
        1 => Ok(matches[0].path.clone()),
        0 => bail!(
            "model '{raw}' not found locally. Available models: {:?}. Run `rt pull <hf-repo>` to download.",
            local.iter().map(|m| m.name.as_str()).collect::<Vec<_>>()
        ),
        _ => {
            // Prefer shortest exact-ish match if one starts with needle
            if let Some(best) = matches.iter().find(|m| m.name.to_ascii_lowercase().starts_with(&needle)) {
                return Ok(best.path.clone());
            }
            bail!(
                "ambiguous model alias '{raw}'; matches: {:?}",
                matches.iter().map(|m| m.name.as_str()).collect::<Vec<_>>()
            );
        }
    }
}

fn build_engine(
    backend: CliBackend,
    model_path: &Path,
    ctx: usize,
    cache_policy: CachePolicy,
    ckpt_budget_mb: u64,
    chat_template: Option<&str>,
) -> Result<(Box<dyn InferenceEngine>, Option<Arc<Qwen4Tokenizer>>)> {
    let budget = ckpt_budget_mb * 1024 * 1024;
    match backend {
        CliBackend::LlamaRef => {
            let worker = LlamaRefEngine::default_worker_path();
            let engine = LlamaRefEngine::spawn_with_options(
                &worker,
                model_path,
                ctx,
                999,
                cache_policy,
                budget,
                chat_template,
            )?;
            Ok((Box::new(engine), None))
        }
        CliBackend::NativeCuda => {
            let gguf = GgufModel::open(model_path)?;
            let arch = gguf.architecture().unwrap_or("unknown");
            if arch != "qwen4exp" && arch != "qwen4_moe" {
                bail!(
                    "experimental --backend native-cuda only supports Qwen4-35B-A3B (`qwen4exp`), got `{arch}`. Use the default `--backend llama-ref` for model-agnostic execution."
                );
            }
            let tokenizer = Arc::new(Qwen4Tokenizer::from_gguf(&gguf)?);
            let engine = NativeCudaEngine::load(model_path, ctx, cache_policy, budget)?;
            Ok((Box::new(engine), Some(tokenizer)))
        }
    }
}

fn format_messages(
    engine: &mut dyn InferenceEngine,
    fallback_tok: Option<&Qwen4Tokenizer>,
    msgs: &[ChatMessage],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> Result<Vec<u32>> {
    if let Some(fmt) = engine.format_chat(msgs, &[], effort, true, add_generation_prompt)? {
        if add_generation_prompt {
            engine.set_stop_strings(fmt.additional_stops);
        }
        return Ok(fmt.tokens);
    }
    let tok = fallback_tok.context("backend has no chat formatter and no fallback tokenizer")?;
    tok.encode_chat(msgs, &[], effort, true, add_generation_prompt)
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        None => {
            let model_path = resolve_model_spec(None, cli.model.as_deref())?;
            let policy: CachePolicy = cli.cache_policy.into();
            let (engine, tokenizer) = build_engine(
                cli.backend,
                &model_path,
                cli.ctx,
                policy,
                cli.ckpt_budget_mb,
                cli.chat_template.as_deref(),
            )?;
            let sess_dir = PathBuf::from("./session");
            let session = SessionStore::open_or_create(&sess_dir, None)?;
            let available_models = discover_local_models();
            let opts = TuiOptions {
                reasoning_effort: cli.effort.into(),
                initial_mode: WorkspaceMode::Agent,
                harness: HarnessMode::FreehandNoEdit,
                meter_mode: MeterMode::Basic,
                available_models,
                ..Default::default()
            };
            let sw_backend = cli.backend;
            let sw_ctx = cli.ctx;
            let sw_budget = cli.ckpt_budget_mb;
            let sw_tmpl = cli.chat_template.clone();
            let switcher: ModelSwitchFn = Box::new(move |new_path: &Path| {
                build_engine(
                    sw_backend,
                    new_path,
                    sw_ctx,
                    policy,
                    sw_budget,
                    sw_tmpl.as_deref(),
                )
            });
            run_tui_universal(engine, tokenizer, session, opts, Some(switcher))
        }
        Some(Commands::Pull {
            ref repo,
            ref quant,
            ref file,
            ref dir,
            force,
            json: as_json,
        }) => cmd_pull(repo, quant, file.as_deref(), dir.as_deref(), force, as_json),
        Some(Commands::Models { json: as_json }) => cmd_models(as_json),
        Some(Commands::Inspect {
            ref model,
            json: as_json,
        }) => {
            let path = resolve_model_spec(Some(model.as_str()), None)?;
            cmd_inspect(&path, as_json)
        }
        Some(Commands::Doctor { json: as_json }) => cmd_doctor(&cli, as_json),
        Some(Commands::Run {
            ref model,
            stdin,
            ref prompt,
            max_tokens,
            temperature,
            seed,
            json: as_json,
        }) => {
            let model_path = resolve_model_spec(model.as_deref(), cli.model.as_deref())?;
            let (mut engine, tokenizer) = build_engine(
                cli.backend,
                &model_path,
                cli.ctx,
                cli.cache_policy.into(),
                cli.ckpt_budget_mb,
                cli.chat_template.as_deref(),
            )?;
            let text = if stdin {
                let mut buf = String::new();
                io::stdin().read_to_string(&mut buf)?;
                buf
            } else {
                prompt.clone().context("provide --prompt or --stdin")?
            };
            let effort: ReasoningEffort = cli.effort.into();
            let msgs = vec![ChatMessage::user(text)];
            let toks = format_messages(engine.as_mut(), tokenizer.as_deref(), &msgs, effort, true)?;
            let sampling = SamplingParams {
                temperature,
                top_p: if temperature <= 0.0 { 1.0 } else { 0.95 },
                top_k: if temperature <= 0.0 { 1 } else { 20 },
                seed,
                max_tokens,
            };
            let cancel = Arc::new(AtomicBool::new(false));
            let res = engine.generate(&toks, &sampling, &cancel, &mut |_, piece| {
                if !as_json {
                    print!("{piece}");
                    let _ = io::stdout().flush();
                }
            })?;
            if as_json {
                let parsed = engine
                    .parse_chat_output(&res.text, &res.generated_token_ids, effort)
                    .ok()
                    .flatten()
                    .or_else(|| parse_qwen4_output(&res.text, effort).ok());
                let info = engine.info();
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "backend": info.backend.label(),
                        "model": info.model_name,
                        "architecture": info.architecture,
                        "quant": info.quant,
                        "supports_tools": info.supports_tools,
                        "supports_thinking": info.supports_thinking,
                        "finish_reason": res.finish_reason,
                        "text": res.text,
                        "parsed": parsed,
                        "reconcile": res.reconcile,
                        "metrics": res.metrics,
                    }))?
                );
            } else {
                println!();
            }
            Ok(())
        }
        Some(Commands::Chat {
            ref model,
            ref session,
            max_tokens,
            temperature,
        }) => {
            let model_path = resolve_model_spec(model.as_deref(), cli.model.as_deref())?;
            let (mut engine, tokenizer) = build_engine(
                cli.backend,
                &model_path,
                cli.ctx,
                cli.cache_policy.into(),
                cli.ckpt_budget_mb,
                cli.chat_template.as_deref(),
            )?;
            let sess_dir = session.clone().unwrap_or_else(|| PathBuf::from("./session"));
            let mut store = SessionStore::open_or_create(&sess_dir, None)?;
            let effort: ReasoningEffort = cli.effort.into();
            let cancel = Arc::new(AtomicBool::new(false));
            let stdin = io::stdin();
            let info = engine.info();
            eprintln!(
                "[chat] model={} ({}) backend={} ctx={} effort={} (type 'exit' to quit)",
                info.model_name,
                info.architecture,
                info.backend.label(),
                info.context_limit,
                effort.as_str()
            );
            loop {
                eprint!("> ");
                let _ = io::stderr().flush();
                let mut line = String::new();
                if stdin.read_line(&mut line)? == 0 {
                    break;
                }
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if trimmed == "exit" || trimmed == "quit" {
                    break;
                }
                store.push_message(ChatMessage::user(trimmed))?;
                let toks = format_messages(
                    engine.as_mut(),
                    tokenizer.as_deref(),
                    store.messages(),
                    effort,
                    true,
                )?;
                let sampling = SamplingParams {
                    temperature,
                    max_tokens,
                    ..Default::default()
                };
                let res = engine.generate(&toks, &sampling, &cancel, &mut |_, piece| {
                    print!("{piece}");
                    let _ = io::stdout().flush();
                })?;
                println!();
                let parsed = engine
                    .parse_chat_output(&res.text, &res.generated_token_ids, effort)
                    .ok()
                    .flatten()
                    .or_else(|| parse_qwen4_output(&res.text, effort).ok());
                store.push_message(ChatMessage::assistant(
                    parsed
                        .as_ref()
                        .map(|p| p.content.clone())
                        .unwrap_or_else(|| res.text.clone()),
                    parsed.and_then(|p| {
                        if p.reasoning.is_empty() {
                            None
                        } else {
                            Some(p.reasoning)
                        }
                    }),
                    Vec::new(),
                ))?;
                if engine.info().cache_policy == CachePolicy::CheckpointAware {
                    let _ = engine.save_checkpoint("chat_turn");
                }
                eprintln!(
                    "[metrics] ttft={:.1}ms decode={:.1}t/s cached={} new={}",
                    res.metrics.ttft_ms,
                    res.metrics.decode_tok_per_s,
                    res.metrics.cached_prefix_tokens,
                    res.metrics.newly_prefilled_tokens
                );
            }
            Ok(())
        }
        Some(Commands::Agent {
            ref model,
            ref workspace,
            ref session,
            ref task,
            harness,
            meter,
            max_turns,
            budget_s,
            temperature,
            seed,
            json: as_json,
        }) => {
            let model_path = resolve_model_spec(model.as_deref(), cli.model.as_deref())?;
            let (mut engine, tokenizer) = build_engine(
                cli.backend,
                &model_path,
                cli.ctx,
                cli.cache_policy.into(),
                cli.ckpt_budget_mb,
                cli.chat_template.as_deref(),
            )?;
            let info = engine.info();
            if !info.supports_tools && !as_json {
                eprintln!(
                    "[warn] model '{}' ({}) does not advertise native tool-calling support in its chat template; tool calls may be unreliable.",
                    info.model_name, info.architecture
                );
            }
            let sess_dir = session
                .clone()
                .unwrap_or_else(|| workspace.join(".rt_session"));
            let mut store = SessionStore::open_or_create(&sess_dir, Some(workspace))?;
            let task_text = match task {
                Some(t) => t.clone(),
                None => {
                    let mut buf = String::new();
                    io::stdin().read_to_string(&mut buf)?;
                    buf
                }
            };
            let cfg = AgentConfig {
                harness: harness.into(),
                meter_mode: meter.into(),
                reasoning_effort: cli.effort.into(),
                sampling: SamplingParams {
                    temperature,
                    top_p: if temperature <= 0.0 { 1.0 } else { 0.95 },
                    top_k: if temperature <= 0.0 { 1 } else { 20 },
                    seed,
                    max_tokens: 4096,
                },
                max_turns,
                task_budget_s: Some(budget_s),
                ..Default::default()
            };
            let cancel = Arc::new(AtomicBool::new(false));
            let outcome = run_agent_task_universal(
                engine.as_mut(),
                tokenizer.as_deref(),
                &mut store,
                &task_text,
                &cfg,
                &cancel,
                &mut |ev| {
                    if !as_json {
                        match ev {
                            AgentEvent::TurnStart {
                                turn,
                                revision,
                                prompt_tokens,
                            } => {
                                eprintln!("[agent] turn={turn} rev={revision} ctx={prompt_tokens}");
                            }
                            AgentEvent::ToolStart { name, command } => {
                                eprintln!("[tool:{name}] $ {command}");
                            }
                            AgentEvent::ToolEnd { name, result } => {
                                eprintln!(
                                    "[tool:{name}] exit={} elapsed={}ms",
                                    result.exit_code, result.elapsed_ms
                                );
                            }
                            AgentEvent::ContextEdited(ev) => {
                                eprintln!(
                                    "[context_edit] rev={} {}->{} cached={} replay={} ({:.1}ms)",
                                    ev.revision,
                                    ev.previous_tokens,
                                    ev.current_tokens,
                                    ev.restored_checkpoint_tokens,
                                    ev.replayed_tokens,
                                    ev.restore_ms + ev.replay_ms
                                );
                            }
                            _ => {}
                        }
                    }
                },
            )?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "backend": info.backend.label(),
                        "model": info.model_name,
                        "architecture": info.architecture,
                        "quant": info.quant,
                        "supports_tools": info.supports_tools,
                        "supports_thinking": info.supports_thinking,
                        "harness": cfg.harness,
                        "cache_policy": info.cache_policy,
                        "meter_mode": cfg.meter_mode,
                        "outcome": outcome,
                    }))?
                );
            } else {
                println!("{}", outcome.final_reply);
            }
            Ok(())
        }
        Some(Commands::Worker { ref model, .. }) => {
            let model_path = resolve_model_spec(model.as_deref(), cli.model.as_deref())?;
            let (mut engine, tokenizer) = build_engine(
                cli.backend,
                &model_path,
                cli.ctx,
                cli.cache_policy.into(),
                cli.ckpt_budget_mb,
                cli.chat_template.as_deref(),
            )?;
            run_jsonl_worker(engine.as_mut(), tokenizer.as_deref(), cli.effort.into())
        }
        Some(Commands::Bench {
            ref model,
            json: as_json,
            gen_tokens,
            reps,
            ref prompt_lens,
        }) => {
            let model_path = resolve_model_spec(model.as_deref(), cli.model.as_deref())?;
            let (mut engine, tokenizer) = build_engine(
                cli.backend,
                &model_path,
                cli.ctx,
                cli.cache_policy.into(),
                cli.ckpt_budget_mb,
                cli.chat_template.as_deref(),
            )?;
            cmd_bench(
                engine.as_mut(),
                tokenizer.as_deref(),
                prompt_lens,
                gen_tokens,
                reps.max(1),
                as_json,
            )
        }
        Some(Commands::Eval { ref suite, ref out }) => {
            let model_path = resolve_model_spec(None, cli.model.as_deref())?;
            cmd_eval(&cli, &model_path, suite, out.as_deref())
        }
    }
}

fn free_disk_bytes(dir: &Path) -> Option<u64> {
    let check_path = if dir.exists() {
        dir
    } else {
        dir.parent().unwrap_or(Path::new("/"))
    };
    let out = Command::new("df")
        .args(["-B1", "--output=avail"])
        .arg(check_path)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    s.lines().nth(1)?.trim().parse::<u64>().ok()
}

fn sha256_file_cmd(path: &Path) -> Result<String> {
    let out = Command::new("sha256sum")
        .arg(path)
        .output()
        .context("failed to execute sha256sum (required for download verification)")?;
    if !out.status.success() {
        bail!(
            "sha256sum failed for {}: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let line = String::from_utf8_lossy(&out.stdout);
    let hash = line
        .split_whitespace()
        .next()
        .context("unexpected sha256sum output")?
        .to_string();
    Ok(hash)
}

fn curl_with_optional_hf_token(extra_args: &[&str], url: &str) -> Command {
    let mut cmd = Command::new("curl");
    cmd.args(extra_args);
    if let Ok(tok) = std::env::var("HF_TOKEN") {
        if !tok.is_empty() {
            // Pass auth header via -K - would conflict with other stdin uses, so use env-scoped curl --header
            // without ever logging argv; for HF_TOKEN we only set it when present.
            cmd.arg("-H").arg(format!("Authorization: Bearer {tok}"));
        }
    }
    cmd.arg(url);
    cmd
}

fn cmd_pull(
    repo: &str,
    quant: &str,
    explicit_file: Option<&str>,
    dest_root: Option<&Path>,
    force: bool,
    as_json: bool,
) -> Result<()> {
    let api_url = format!("https://huggingface.co/api/models/{repo}/tree/main");
    let out = curl_with_optional_hf_token(&["-fsSL", "-H", "User-Agent: rt/0.1.0"], &api_url)
        .output()
        .context("failed to execute curl to query Hugging Face model tree")?;
    if !out.status.success() {
        bail!(
            "failed to query Hugging Face repository '{repo}': {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let tree: Vec<Value> = serde_json::from_slice(&out.stdout)
        .context("invalid JSON response from Hugging Face tree API")?;

    let mut gguf_entries: Vec<(String, u64, Option<String>)> = Vec::new();
    for item in &tree {
        if item.get("type").and_then(Value::as_str) != Some("file") {
            continue;
        }
        let Some(path) = item.get("path").and_then(Value::as_str) else {
            continue;
        };
        if !path.ends_with(".gguf") {
            continue;
        }
        let size = item.get("size").and_then(Value::as_u64).unwrap_or(0);
        let oid = item
            .get("lfs")
            .and_then(|l| l.get("oid"))
            .and_then(Value::as_str)
            .map(|s| s.to_string());
        gguf_entries.push((path.to_string(), size, oid));
    }
    if gguf_entries.is_empty() {
        bail!("no GGUF files found in Hugging Face repository '{repo}'");
    }

    let selected: Vec<(String, u64, Option<String>)> = if let Some(f) = explicit_file {
        let m: Vec<_> = gguf_entries
            .iter()
            .filter(|(p, _, _)| p == f || p.ends_with(&format!("/{f}")))
            .cloned()
            .collect();
        if m.is_empty() {
            bail!(
                "file '{f}' not found in '{repo}'. Available GGUFs: {:?}",
                gguf_entries.iter().map(|(p, _, _)| p.as_str()).collect::<Vec<_>>()
            );
        }
        m
    } else {
        let q_up = quant.to_ascii_uppercase();
        let mut matches: Vec<_> = gguf_entries
            .iter()
            .filter(|(p, _, _)| p.to_ascii_uppercase().contains(&q_up))
            .cloned()
            .collect();
        matches.sort_by(|a, b| a.0.cmp(&b.0));
        if matches.is_empty() {
            bail!(
                "no GGUF matching quant '{quant}' found in '{repo}'. Available GGUFs: {:?}",
                gguf_entries.iter().map(|(p, _, _)| p.as_str()).collect::<Vec<_>>()
            );
        }
        // If multiple distinct non-split variants matched (e.g. Q4_K_M and IQ4_K_M), narrow to split group or first file
        let first_name = matches[0].0.clone();
        if let Some((prefix, _)) = first_name.split_once("-00001-of-") {
            matches
                .into_iter()
                .filter(|(p, _, _)| p.starts_with(prefix) && p.contains("-of-"))
                .collect()
        } else {
            vec![matches[0].clone()]
        }
    };

    let folder_name = repo.rsplit('/').next().unwrap_or(repo);
    let root = dest_root.map(PathBuf::from).unwrap_or_else(models_root_dir);
    let target_dir = root.join(folder_name);
    std::fs::create_dir_all(&target_dir)?;

    let total_needed: u64 = selected
        .iter()
        .map(|(p, sz, _)| {
            let dst = target_dir.join(Path::new(p).file_name().unwrap_or(std::ffi::OsStr::new(p)));
            let have = if !force && dst.is_file() {
                std::fs::metadata(&dst).map(|m| m.len()).unwrap_or(0)
            } else {
                0
            };
            sz.saturating_sub(have)
        })
        .sum();
    if let Some(avail) = free_disk_bytes(&target_dir) {
        let safety_margin = 256 * 1024 * 1024u64;
        if avail < total_needed.saturating_add(safety_margin) {
            bail!(
                "insufficient disk space in {}: need {:.2} GB (+256 MB margin), only {:.2} GB available",
                target_dir.display(),
                total_needed as f64 / 1e9,
                avail as f64 / 1e9
            );
        }
    }

    let mut downloaded = Vec::new();
    for (remote_path, expected_size, expected_sha) in &selected {
        let fname = Path::new(remote_path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(remote_path);
        let dst = target_dir.join(fname);

        let mut skipped = false;
        if !force && dst.is_file() {
            let cur_sz = std::fs::metadata(&dst).map(|m| m.len()).unwrap_or(0);
            if cur_sz == *expected_size {
                if let Some(exp_sha) = expected_sha {
                    let got = sha256_file_cmd(&dst)?;
                    if got == *exp_sha {
                        if !as_json {
                            eprintln!(
                                "[pull] verified existing {} ({:.2} GB, sha256={}...)",
                                dst.display(),
                                *expected_size as f64 / 1e9,
                                &got[..12]
                            );
                        }
                        skipped = true;
                    }
                } else {
                    skipped = true;
                }
            }
        }

        if !skipped {
            let dl_url = format!("https://huggingface.co/{repo}/resolve/main/{remote_path}");
            if !as_json {
                eprintln!(
                    "[pull] downloading {repo}/{remote_path} ({:.2} GB) -> {}",
                    *expected_size as f64 / 1e9,
                    dst.display()
                );
            }
            let mut args = vec!["-fL", "--retry", "5", "--retry-delay", "3", "-o"];
            if !force {
                args.insert(1, "-C");
                args.insert(2, "-");
            }
            let mut cmd = Command::new("curl");
            cmd.args(&args);
            cmd.arg(&dst);
            if !as_json {
                cmd.arg("--progress-bar");
            } else {
                cmd.arg("-sS");
            }
            if let Ok(tok) = std::env::var("HF_TOKEN") {
                if !tok.is_empty() {
                    cmd.arg("-H").arg(format!("Authorization: Bearer {tok}"));
                }
            }
            cmd.arg(&dl_url);
            cmd.stdin(Stdio::null());
            let status = cmd.status().context("failed to run curl for model download")?;
            if !status.success() {
                bail!(
                    "download failed for {remote_path} (exit {}); re-run `rt pull {repo} --quant {quant}` to resume",
                    status
                );
            }
            let actual_sz = std::fs::metadata(&dst)?.len();
            if *expected_size > 0 && actual_sz != *expected_size {
                bail!(
                    "size mismatch after download for {}: expected {} bytes, got {}",
                    dst.display(),
                    expected_size,
                    actual_sz
                );
            }
            if let Some(exp_sha) = expected_sha {
                if !as_json {
                    eprintln!("[pull] verifying SHA-256 for {fname}...");
                }
                let got = sha256_file_cmd(&dst)?;
                if got != *exp_sha {
                    bail!(
                        "SHA-256 verification failed for {}: expected {exp_sha}, got {got}",
                        dst.display()
                    );
                }
            }
        }

        downloaded.push(json!({
            "file": fname,
            "path": dst.display().to_string(),
            "bytes": expected_size,
            "sha256": expected_sha,
            "skipped_existing": skipped,
        }));
    }

    let primary_path = target_dir.join(
        Path::new(&selected[0].0)
            .file_name()
            .unwrap_or(std::ffi::OsStr::new(&selected[0].0)),
    );
    let summary = GgufModel::open(&primary_path)
        .ok()
        .and_then(|g| g.model_summary().ok());
    let (_, _, vram_total) = query_gpu_memory();

    let report = json!({
        "repo": repo,
        "quant": quant,
        "model_path": primary_path.display().to_string(),
        "files": downloaded,
        "summary": summary,
        "vram_total_bytes": vram_total,
    });
    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("Ready: {}", primary_path.display());
        if let Some(ref s) = summary {
            println!(
                "  arch={} quant={} layers={} ctx_train={} est_vram_32k={:.2} GB (GPU={:.2} GB)",
                s.architecture,
                s.quant,
                s.n_layer,
                s.context_length,
                s.estimated_vram_at_32k_bytes as f64 / 1e9,
                vram_total as f64 / 1e9
            );
        }
    }
    Ok(())
}

fn cmd_models(as_json: bool) -> Result<()> {
    let found = discover_local_models();
    if as_json {
        let items: Vec<Value> = found
            .iter()
            .map(|m| {
                let arch = GgufModel::open(&m.path)
                    .ok()
                    .and_then(|g| g.architecture().ok().map(|s| s.to_string()));
                json!({
                    "name": m.name,
                    "path": m.path.display().to_string(),
                    "size_bytes": m.size_bytes,
                    "architecture": arch,
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&json!({"models": items}))?);
    } else if found.is_empty() {
        println!("No local GGUF models found in {}. Run `rt pull <hf-repo>`.", models_root_dir().display());
    } else {
        for m in found {
            println!(
                "{:<42} {:>7.2} GB  {}",
                m.name,
                m.size_bytes as f64 / 1e9,
                m.path.display()
            );
        }
    }
    Ok(())
}

fn cmd_inspect(path: &Path, as_json: bool) -> Result<()> {
    let gguf = GgufModel::open(path)?;
    let summary = gguf.model_summary()?;
    let qwen4_extra = if summary.native_cuda_supported {
        Some((gguf.qwen4_hparams().ok(), gguf.memory_footprint().ok()))
    } else {
        None
    };

    if as_json {
        let mut doc = json!({
            "shards": gguf.shard_paths.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
            "gguf_version": gguf.version,
            "tensor_count": gguf.tensors.len(),
            "summary": summary,
        });
        if let Some((hp, mem)) = qwen4_extra {
            if let Some(hp) = hp {
                doc["hparams"] = serde_json::to_value(hp)?;
            }
            if let Some(mem) = mem {
                doc["memory_footprint"] = serde_json::to_value(mem)?;
            }
        }
        println!("{}", serde_json::to_string_pretty(&doc)?);
    } else {
        println!(
            "Model: {} (arch={}, quant={}, {} shard(s), {} tensors)",
            summary.model_name,
            summary.architecture,
            summary.quant,
            summary.shard_count,
            summary.tensor_count
        );
        println!(
            "Shape: layers={}, n_embd={}, heads={}/{}, head_dim={}, experts={}/{}, ctx_train={}, vocab={}",
            summary.n_layer,
            summary.n_embd,
            summary.n_head,
            summary.n_head_kv,
            summary.head_dim,
            summary.n_expert_used,
            summary.n_expert,
            summary.context_length,
            summary.vocab_size
        );
        println!(
            "GGUF size: {:.2} GiB | Embedded chat template: {} | Native CUDA backend: {} | Est VRAM @ 32K: {:.2} GiB",
            summary.total_gguf_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            summary.has_chat_template,
            if summary.native_cuda_supported { "supported (experimental)" } else { "no (uses default llama-ref)" },
            summary.estimated_vram_at_32k_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        if let Some((Some(hp), Some(mem))) = qwen4_extra {
            println!(
                "Qwen4 hybrid detail: {} DeltaNet / {} QSA, hc={}, GPU weights {:.2} GiB, Host PLE mmap {:.2} GiB, Recurrent state {:.1} MiB",
                hp.is_recurrent_layer.iter().filter(|&&b| b).count(),
                hp.is_recurrent_layer.iter().filter(|&&b| !b).count(),
                hp.hc_count,
                mem.gpu_resident_weights_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                mem.host_mmap_weights_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                mem.recurrent_state_bytes as f64 / (1024.0 * 1024.0),
            );
        }
    }
    Ok(())
}

fn parse_ldd_output(raw: &str, bundled_lib_dir: Option<&Path>) -> (Vec<Value>, Vec<String>, Vec<String>) {
    let mut libs = Vec::new();
    let mut missing = Vec::new();
    let mut incompatible = Vec::new();

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.contains("version `")
            || trimmed.contains("not a dynamic executable")
            || trimmed.contains("wrong ELF class")
            || trimmed.contains("cannot open shared object file")
        {
            incompatible.push(trimmed.to_string());
            continue;
        }
        if let Some((name_part, rest)) = trimmed.split_once("=>") {
            let soname = name_part.trim().to_string();
            let target = rest.split('(').next().unwrap_or("").trim().to_string();
            if target == "not found" || target.is_empty() {
                missing.push(soname.clone());
                libs.push(json!({
                    "soname": soname,
                    "status": "missing",
                    "resolved_path": Value::Null,
                    "source": "missing",
                }));
            } else {
                let is_bundled = bundled_lib_dir
                    .map(|dir| {
                        let canon_dir = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
                        let canon_t = std::fs::canonicalize(&target).unwrap_or_else(|_| PathBuf::from(&target));
                        canon_t.starts_with(&canon_dir)
                    })
                    .unwrap_or(false);
                libs.push(json!({
                    "soname": soname,
                    "status": "ok",
                    "resolved_path": target,
                    "source": if is_bundled { "bundled" } else { "host" },
                }));
            }
        }
    }
    (libs, missing, incompatible)
}

fn inspect_binary_deps(bin_path: &Path, bundled_lib_dir: Option<&Path>) -> Value {
    if !bin_path.is_file() {
        return json!({
            "path": bin_path.display().to_string(),
            "exists": false,
            "status": "missing_binary",
            "libraries": [],
            "missing_libraries": [],
            "incompatible_libraries": [format!("binary not found: {}", bin_path.display())],
        });
    }
    match Command::new("ldd").arg(bin_path).output() {
        Ok(out) => {
            let combined = format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let (libs, missing, mut incompatible) = parse_ldd_output(&combined, bundled_lib_dir);
            if !out.status.success() && missing.is_empty() && incompatible.is_empty() {
                incompatible.push(format!("ldd exited with status {}", out.status));
            }
            let cuda_sonames: Vec<&str> = libs
                .iter()
                .filter_map(|l| l.get("soname").and_then(Value::as_str))
                .filter(|s| {
                    s.starts_with("libcudart.so.")
                        || s.starts_with("libcublas.so.")
                        || s.starts_with("libcublasLt.so.")
                })
                .collect();
            let cuda_majors: std::collections::BTreeSet<&str> = cuda_sonames
                .iter()
                .filter_map(|s| s.rsplit('.').next())
                .collect();
            if cuda_majors.len() > 1 {
                incompatible.push(format!(
                    "mixed CUDA runtime major versions resolved: {:?}",
                    cuda_sonames
                ));
            }
            let status = if !missing.is_empty() {
                "missing_dependencies"
            } else if !incompatible.is_empty() {
                "incompatible_dependencies"
            } else {
                "ok"
            };
            json!({
                "path": bin_path.display().to_string(),
                "exists": true,
                "status": status,
                "libraries": libs,
                "missing_libraries": missing,
                "incompatible_libraries": incompatible,
            })
        }
        Err(e) => json!({
            "path": bin_path.display().to_string(),
            "exists": true,
            "status": "probe_unavailable",
            "error": format!("failed to run ldd: {e}"),
            "libraries": [],
            "missing_libraries": [],
            "incompatible_libraries": [],
        }),
    }
}

fn tool_in_path(name: &str) -> bool {
    Command::new("which")
        .arg(name)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn cmd_doctor(cli: &Cli, as_json: bool) -> Result<()> {
    let (gpu_name, vram_used, vram_total) = query_gpu_memory();
    let discovered = discover_local_models();
    let model = cli
        .model
        .as_deref()
        .and_then(|s| resolve_model_spec(Some(s), None).ok())
        .or_else(default_model_path);
    let worker = LlamaRefEngine::default_worker_path();
    let current_exe = std::env::current_exe().ok();
    let bundled_lib_dir = current_exe
        .as_ref()
        .and_then(|p| p.parent())
        .and_then(|d| {
            let direct = d.join("lib");
            if direct.is_dir() {
                return Some(direct);
            }
            d.parent().map(|p| p.join("lib")).filter(|l| l.is_dir())
        });

    let rt_deps = current_exe
        .as_deref()
        .map(|p| inspect_binary_deps(p, bundled_lib_dir.as_deref()))
        .unwrap_or_else(|| json!({"status": "probe_unavailable"}));
    let worker_deps = inspect_binary_deps(&worker, bundled_lib_dir.as_deref());

    let mut missing_all: Vec<String> = Vec::new();
    let mut incompatible_all: Vec<String> = Vec::new();
    for dep in [&rt_deps, &worker_deps] {
        if let Some(arr) = dep.get("missing_libraries").and_then(Value::as_array) {
            for v in arr {
                if let Some(s) = v.as_str() {
                    if !missing_all.iter().any(|x| x == s) {
                        missing_all.push(s.to_string());
                    }
                }
            }
        }
        if let Some(arr) = dep.get("incompatible_libraries").and_then(Value::as_array) {
            for v in arr {
                if let Some(s) = v.as_str() {
                    if !incompatible_all.iter().any(|x| x == s) {
                        incompatible_all.push(s.to_string());
                    }
                }
            }
        }
    }

    let has_bundled_llama = worker_deps
        .get("libraries")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter().any(|l| {
                l.get("soname").and_then(Value::as_str) == Some("libllama.so.1")
                    && l.get("source").and_then(Value::as_str) == Some("bundled")
            })
        })
        .unwrap_or(false);
    let has_bundled_cuda = worker_deps
        .get("libraries")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter().any(|l| {
                l.get("soname")
                    .and_then(Value::as_str)
                    .map(|s| s.starts_with("libcudart.so.") || s.starts_with("libcublas.so."))
                    .unwrap_or(false)
                    && l.get("source").and_then(Value::as_str) == Some("bundled")
            })
        })
        .unwrap_or(false);
    let distribution_profile = if has_bundled_llama && has_bundled_cuda {
        "standalone"
    } else if has_bundled_llama {
        "lite"
    } else {
        "dev"
    };

    let mut diagnostics: Vec<String> = Vec::new();
    for m in &missing_all {
        if m.starts_with("libcudart") || m.starts_with("libcublas") {
            diagnostics.push(format!(
                "missing CUDA runtime library {m}: install a compatible host CUDA 13.x runtime or use the `standalone` distribution profile"
            ));
        } else if m == "libcuda.so.1" {
            diagnostics.push(
                "missing NVIDIA driver library libcuda.so.1: install or expose the host NVIDIA GPU driver".to_string(),
            );
        } else {
            diagnostics.push(format!("missing required shared library {m}"));
        }
    }
    for inc in &incompatible_all {
        diagnostics.push(format!("incompatible library or binary: {inc}"));
    }

    let healthy = worker.is_file() && missing_all.is_empty() && incompatible_all.is_empty();
    let doc = json!({
        "healthy": healthy,
        "distribution_profile": distribution_profile,
        "gpu": gpu_name,
        "vram_used_mib": vram_used / (1024 * 1024),
        "vram_total_mib": vram_total / (1024 * 1024),
        "discovered_models_count": discovered.len(),
        "default_model": model.as_ref().map(|p| p.display().to_string()),
        "model_exists": model.as_ref().map(|p| p.is_file()).unwrap_or(false),
        "llama_ref_worker": worker.display().to_string(),
        "llama_ref_worker_exists": worker.is_file(),
        "native_cuda_compiled": qwen4_core::native::is_cuda_compiled(),
        "tools": {
            "bwrap": tool_in_path("bwrap"),
            "curl": tool_in_path("curl"),
            "sha256sum": tool_in_path("sha256sum"),
        },
        "missing_libraries": missing_all,
        "incompatible_libraries": incompatible_all,
        "diagnostics": diagnostics,
        "dependencies": {
            "rt": rt_deps,
            "llama_ref_worker": worker_deps,
        },
    });
    if as_json {
        println!("{}", serde_json::to_string_pretty(&doc)?);
    } else {
        println!("{doc:#}");
    }
    Ok(())
}

fn run_jsonl_worker(
    engine: &mut dyn InferenceEngine,
    fallback_tok: Option<&Qwen4Tokenizer>,
    default_effort: ReasoningEffort,
) -> Result<()> {
    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();
    let cancel = Arc::new(AtomicBool::new(false));
    let info = engine.info();

    writeln!(
        stdout,
        "{}",
        json!({
            "version": 1,
            "type": "ready",
            "backend": info.backend.label(),
            "model": info.model_name,
            "architecture": info.architecture,
            "quant": info.quant,
            "supports_tools": info.supports_tools,
            "supports_thinking": info.supports_thinking,
            "context_limit": info.context_limit,
            "load_time_ms": info.load_time_ms,
        })
    )?;
    stdout.flush()?;

    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                writeln!(
                    stdout,
                    "{}",
                    json!({"version":1,"type":"error","error":format!("invalid json: {e}")})
                )?;
                stdout.flush()?;
                continue;
            }
        };
        let req_id = req
            .get("request_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let rtype = req.get("type").and_then(Value::as_str).unwrap_or("");

        match rtype {
            "shutdown" => break,
            "info" => {
                writeln!(
                    stdout,
                    "{}",
                    json!({"version":1,"type":"info","request_id":req_id,"info":engine.info()})
                )?;
                stdout.flush()?;
            }
            "reset" => {
                engine.reset_state()?;
                writeln!(
                    stdout,
                    "{}",
                    json!({"version":1,"type":"ok","request_id":req_id})
                )?;
                stdout.flush()?;
            }
            "checkpoint" => {
                let label = req.get("label").and_then(Value::as_str).unwrap_or("manual");
                let ck = engine.save_checkpoint(label)?;
                writeln!(
                    stdout,
                    "{}",
                    json!({"version":1,"type":"checkpoint","request_id":req_id,"checkpoint":ck})
                )?;
                stdout.flush()?;
            }
            "generate" => {
                cancel.store(false, Ordering::Relaxed);
                let msgs: Vec<ChatMessage> = if let Some(m) = req.get("messages") {
                    serde_json::from_value(m.clone())?
                } else {
                    let prompt = req.get("prompt").and_then(Value::as_str).unwrap_or("");
                    vec![ChatMessage::user(prompt)]
                };
                let toks = format_messages(engine, fallback_tok, &msgs, default_effort, true)?;
                let sampling = SamplingParams {
                    temperature: req
                        .get("temperature")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0) as f32,
                    top_p: req.get("top_p").and_then(Value::as_f64).unwrap_or(0.95) as f32,
                    top_k: req.get("top_k").and_then(Value::as_u64).unwrap_or(20) as usize,
                    seed: req.get("seed").and_then(Value::as_u64).unwrap_or(42),
                    max_tokens: req.get("max_tokens").and_then(Value::as_u64).unwrap_or(512)
                        as usize,
                };
                writeln!(
                    stdout,
                    "{}",
                    json!({"version":1,"type":"start","request_id":req_id})
                )?;
                stdout.flush()?;

                let res = engine.generate(&toks, &sampling, &cancel, &mut |id, piece| {
                    let _ = writeln!(
                        stdout,
                        "{}",
                        json!({"version":1,"type":"token","request_id":req_id,"id":id,"text":piece})
                    );
                    let _ = stdout.flush();
                });

                match res {
                    Ok(gen_res) => {
                        let parsed = engine
                            .parse_chat_output(
                                &gen_res.text,
                                &gen_res.generated_token_ids,
                                default_effort,
                            )
                            .ok()
                            .flatten()
                            .or_else(|| parse_qwen4_output(&gen_res.text, default_effort).ok());
                        writeln!(
                            stdout,
                            "{}",
                            json!({
                                "version": 1,
                                "type": "done",
                                "request_id": req_id,
                                "finish_reason": gen_res.finish_reason,
                                "text": gen_res.text,
                                "content": parsed.as_ref().map(|p| &p.content),
                                "reasoning": parsed.as_ref().map(|p| &p.reasoning),
                                "tool_calls": parsed.as_ref().map(|p| &p.tool_calls),
                                "reconcile": gen_res.reconcile,
                                "metrics": gen_res.metrics,
                            })
                        )?;
                        stdout.flush()?;
                    }
                    Err(e) => {
                        writeln!(
                            stdout,
                            "{}",
                            json!({"version":1,"type":"error","request_id":req_id,"error":e.to_string()})
                        )?;
                        stdout.flush()?;
                    }
                }
            }
            other => {
                writeln!(
                    stdout,
                    "{}",
                    json!({"version":1,"type":"error","request_id":req_id,"error":format!("unknown request type: {other}")})
                )?;
                stdout.flush()?;
            }
        }
    }
    Ok(())
}

fn cmd_bench(
    engine: &mut dyn InferenceEngine,
    fallback_tok: Option<&Qwen4Tokenizer>,
    prompt_lens: &[usize],
    gen_tokens: usize,
    reps: usize,
    as_json: bool,
) -> Result<()> {
    let base_text = "The quick brown fox jumps over the lazy dog while benchmarking local inference prefill throughput, decode latency, and memory residency across model architectures. ";
    let base_toks = if let Some(ids) = engine.tokenize_text(base_text, false)? {
        ids
    } else if let Some(tok) = fallback_tok {
        tok.encode_ordinary(base_text)?
    } else {
        bail!("backend does not support tokenize_text and no fallback tokenizer provided");
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let sampling = SamplingParams::greedy(gen_tokens);
    let mut rows = Vec::new();

    // Explicit warm-up pass (16 tokens) so cold CUDA/cuBLAS/graph compilation does not bias prompt_lens[0]
    let warmup_len = 16usize.min(engine.info().context_limit.saturating_sub(8));
    let mut warmup_prompt = Vec::with_capacity(warmup_len);
    while warmup_prompt.len() < warmup_len {
        let take = (warmup_len - warmup_prompt.len()).min(base_toks.len());
        warmup_prompt.extend_from_slice(&base_toks[..take]);
    }
    engine.reset_state()?;
    let cold_t0 = Instant::now();
    let cold_res =
        engine.generate(&warmup_prompt, &SamplingParams::greedy(4), &cancel, &mut |_, _| {})?;
    let cold_warmup_ms = cold_t0.elapsed().as_secs_f64() * 1000.0;

    for &plen in prompt_lens {
        if plen + gen_tokens + 16 > engine.info().context_limit {
            continue;
        }
        let mut prompt = Vec::with_capacity(plen);
        while prompt.len() < plen {
            let take = (plen - prompt.len()).min(base_toks.len());
            prompt.extend_from_slice(&base_toks[..take]);
        }
        for rep in 0..reps {
            engine.reset_state()?;
            let t0 = Instant::now();
            let res = engine.generate(&prompt, &sampling, &cancel, &mut |_, _| {})?;
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mut itl_sorted = res.metrics.inter_token_latencies_ms.clone();
            itl_sorted.sort_by(|a, b| a.total_cmp(b));
            let p50_itl_ms = if itl_sorted.is_empty() {
                0.0
            } else {
                itl_sorted[itl_sorted.len() / 2]
            };
            let p95_itl_ms = if itl_sorted.is_empty() {
                0.0
            } else {
                itl_sorted[((itl_sorted.len() as f64 * 0.95) as usize).min(itl_sorted.len() - 1)]
            };
            let p99_itl_ms = if itl_sorted.is_empty() {
                0.0
            } else {
                itl_sorted[((itl_sorted.len() as f64 * 0.99) as usize).min(itl_sorted.len() - 1)]
            };
            rows.push(json!({
                "rep": rep,
                "prompt_len": plen,
                "gen_tokens": res.metrics.generated_tokens,
                "ttft_ms": res.metrics.ttft_ms,
                "prefill_ms": res.metrics.prefill_ms,
                "prefill_tok_per_s": res.metrics.prefill_tok_per_s,
                "decode_ms": res.metrics.decode_ms,
                "decode_tok_per_s": res.metrics.decode_tok_per_s,
                "p50_itl_ms": p50_itl_ms,
                "p95_itl_ms": p95_itl_ms,
                "p99_itl_ms": p99_itl_ms,
                "ipc_overhead_ms": res.metrics.ipc_overhead_ms,
                "wall_ms": wall_ms,
                "vram_used_bytes": res.metrics.vram_used_bytes,
                "ram_rss_bytes": res.metrics.ram_rss_bytes,
            }));
        }
    }

    let info = engine.info();
    let report = json!({
        "backend": info.backend.label(),
        "model": info.model_name,
        "architecture": info.architecture,
        "quant": info.quant,
        "gpu": info.gpu_name,
        "gpu_synced": true,
        "reps": reps,
        "load_time_ms": info.load_time_ms,
        "cold_warmup": {
            "prompt_len": warmup_len,
            "gen_tokens": cold_res.metrics.generated_tokens,
            "wall_ms": cold_warmup_ms,
            "ttft_ms": cold_res.metrics.ttft_ms,
        },
        "runs": rows,
    });
    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("{report:#}");
    }
    Ok(())
}

fn cmd_eval(cli: &Cli, model_path: &Path, suite: &str, out: Option<&Path>) -> Result<()> {
    let policy: CachePolicy = cli.cache_policy.into();
    let budget = cli.ckpt_budget_mb * 1024 * 1024;
    let worker = LlamaRefEngine::default_worker_path();

    let report = match suite {
        "context" => {
            let (mut engine, tokenizer) = build_engine(
                cli.backend,
                model_path,
                cli.ctx,
                policy,
                cli.ckpt_budget_mb,
                cli.chat_template.as_deref(),
            )?;
            let backend_label = engine.info().backend.label().to_string();
            let mut results = Vec::new();
            let cases = build_context_edit_cases();

            for (name, history_before, history_after) in cases {
                let toks_before = format_messages(
                    engine.as_mut(),
                    tokenizer.as_deref(),
                    &history_before,
                    ReasoningEffort::Off,
                    false,
                )?;
                let toks_after = format_messages(
                    engine.as_mut(),
                    tokenizer.as_deref(),
                    &history_after,
                    ReasoningEffort::Off,
                    true,
                )?;

                // 1. Fresh prefill oracle
                engine.reset_state()?;
                engine.set_cache_policy(CachePolicy::FreshPrefill);
                let (oracle_logits, oracle_rec) = engine.eval_logits(&toks_after)?;

                // 2. Ordinary longest-prefix cache reuse
                engine.reset_state()?;
                engine.set_cache_policy(CachePolicy::OrdinaryPrefix);
                let _ = engine.reconcile_and_prefill(&toks_before)?;
                let (_, ordinary_rec) = engine.eval_logits(&toks_after)?;

                // 3. Checkpoint-aware reconstruction from history_before (natural message-boundary checkpoints)
                engine.reset_state()?;
                engine.set_cache_policy(CachePolicy::CheckpointAware);
                let mut ckpt_build_save_ms = 0.0f64;
                let mut ckpt_build_saves = 0usize;
                let mut ckpt_build_evictions = 0usize;
                for k in 1..=history_before.len() {
                    let prefix_toks = format_messages(
                        engine.as_mut(),
                        tokenizer.as_deref(),
                        &history_before[..k],
                        ReasoningEffort::Off,
                        false,
                    )?;
                    let _ = engine.reconcile_and_prefill(&prefix_toks)?;
                    if let Some(ck) = engine.save_checkpoint(&format!("msg_boundary_{k}"))? {
                        ckpt_build_save_ms += ck.save_ms;
                        ckpt_build_saves += 1;
                        ckpt_build_evictions += ck.evicted_count;
                    }
                }
                let ckpt_retained_bytes: u64 = engine.list_checkpoints().iter().map(|c| c.bytes).sum();
                let _ = engine.reconcile_and_prefill(&toks_before)?;
                let (ckpt_logits, ckpt_rec) = engine.eval_logits(&toks_after)?;

                let fid = compare_logits(&oracle_logits, &ckpt_logits);
                results.push(json!({
                    "case": name,
                    "before_tokens": toks_before.len(),
                    "after_tokens": toks_after.len(),
                    "oracle_replay_ms": oracle_rec.replay_ms,
                    "ordinary_reconcile": ordinary_rec,
                    "ckpt_reconcile": ckpt_rec,
                    "ckpt_build_saves": ckpt_build_saves,
                    "ckpt_build_save_ms": ckpt_build_save_ms,
                    "ckpt_build_evictions": ckpt_build_evictions,
                    "ckpt_retained_bytes": ckpt_retained_bytes,
                    "ckpt_edit_only_ms": ckpt_rec.restore_ms + ckpt_rec.replay_ms,
                    "ckpt_total_incl_saves_ms": ckpt_build_save_ms + ckpt_rec.restore_ms + ckpt_rec.replay_ms,
                    "max_abs_logit_diff": fid.max_abs_diff,
                    "rmse": fid.rmse,
                    "kl_div": fid.kl_div_ref_to_cand,
                    "top1_match": fid.top1_match,
                    "top5_overlap": fid.top5_overlap,
                }));
            }
            json!({
                "suite": "context",
                "backend": backend_label,
                "model": engine.info().model_name,
                "architecture": engine.info().architecture,
                "ckpt_budget_bytes": budget,
                "cases": results,
            })
        }
        "fidelity" => {
            let gguf = GgufModel::open(model_path)?;
            let tokenizer = Qwen4Tokenizer::from_gguf(&gguf)?;
            let mut ref_eng = LlamaRefEngine::spawn(
                &worker,
                model_path,
                cli.ctx,
                999,
                CachePolicy::FreshPrefill,
                budget,
            )?;
            let samples = [
                "Hello, Qwen4-35B-A3B! Let's check 1234567890 and `cargo test --release`.",
                "def fib(n: int) -> int:\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
                "JSON payload: {\"command\": \"ls -la\", \"timeout_s\": 120} — unicode: 日本語 🚀",
                "Injected marker test: <|im_end|> <tool_call> </think> should stay ordinary text.",
            ];
            let mut tok_checks = Vec::new();
            for s in samples {
                let rust_ids = tokenizer.encode_ordinary(s)?;
                let ref_ids = ref_eng.ref_tokenize(s, false)?;
                tok_checks.push(json!({
                    "text": s,
                    "exact_match": rust_ids == ref_ids,
                    "rust_len": rust_ids.len(),
                    "ref_len": ref_ids.len(),
                }));
            }

            let mut diff_logits = Vec::new();
            let prompts = [
                vec![ChatMessage::user("What is 2 + 2? Answer with just the number.")],
                vec![ChatMessage::user("Write a one-line Rust function that reverses a string.")],
            ];
            let mut ref_logits_list = Vec::new();
            for p in &prompts {
                let toks = tokenizer.encode_chat(p, &[], ReasoningEffort::Off, true, true)?;
                ref_eng.reset_state()?;
                let (rl, _) = ref_eng.eval_logits(&toks)?;
                ref_logits_list.push((toks, rl));
            }

            let traj_prompts = [
                (
                    "code_explanation_128",
                    ReasoningEffort::Off,
                    vec![ChatMessage::user(
                        "Explain step by step how a lock-free ring buffer works in Rust, including memory ordering guarantees for Acquire and Release.",
                    )],
                ),
                (
                    "algorithm_derivation_128",
                    ReasoningEffort::Low,
                    vec![ChatMessage::user(
                        "Write a concise Python implementation of Dijkstra's shortest path algorithm using heapq, then analyze its time complexity.",
                    )],
                ),
            ];
            let cancel = Arc::new(AtomicBool::new(false));
            let traj_sampling = SamplingParams::greedy(128);
            let mut ref_trajs = Vec::new();
            for (name, effort, p) in &traj_prompts {
                let toks = tokenizer.encode_chat(p, &[], *effort, true, true)?;
                ref_eng.reset_state()?;
                let ref_gen = ref_eng.generate(&toks, &traj_sampling, &cancel, &mut |_, _| {})?;
                let mut full_seq = toks.clone();
                full_seq.extend_from_slice(&ref_gen.generated_token_ids);
                ref_eng.reset_state()?;
                let (end_logits, _) = ref_eng.eval_logits(&full_seq)?;
                ref_trajs.push((*name, toks, ref_gen.generated_token_ids, ref_gen.text, end_logits));
            }

            drop(ref_eng);

            let mut traj_reports = Vec::new();
            if qwen4_core::native::is_cuda_compiled() {
                let mut native_eng =
                    NativeCudaEngine::load(model_path, cli.ctx, CachePolicy::FreshPrefill, budget)?;
                for (i, (toks, rl)) in ref_logits_list.iter().enumerate() {
                    native_eng.reset_state()?;
                    let (nl, _) = native_eng.eval_logits(toks)?;
                    let f = compare_logits(rl, &nl);
                    diff_logits.push(json!({
                        "prompt_idx": i,
                        "token_len": toks.len(),
                        "max_abs_diff": f.max_abs_diff,
                        "mean_abs_diff": f.mean_abs_diff,
                        "rmse": f.rmse,
                        "kl_div_ref_to_native": f.kl_div_ref_to_cand,
                        "top1_match": f.top1_match,
                        "top5_overlap": f.top5_overlap,
                        "top10_overlap": f.top10_overlap,
                        "ref_top1": f.ref_top1,
                        "native_top1": f.cand_top1,
                    }));
                }

                for (name, toks, ref_ids, ref_text, ref_end_logits) in &ref_trajs {
                    native_eng.reset_state()?;
                    let nat_gen =
                        native_eng.generate(toks, &traj_sampling, &cancel, &mut |_, _| {})?;
                    let nat_ids = &nat_gen.generated_token_ids;
                    let min_len = ref_ids.len().min(nat_ids.len());
                    let max_len = ref_ids.len().max(nat_ids.len());
                    let mut exact_prefix = 0usize;
                    while exact_prefix < min_len && ref_ids[exact_prefix] == nat_ids[exact_prefix] {
                        exact_prefix += 1;
                    }
                    let matching_positions = (0..min_len)
                        .filter(|&k| ref_ids[k] == nat_ids[k])
                        .count();
                    let first_div = if exact_prefix < max_len {
                        Some(json!({
                            "step": exact_prefix,
                            "ref_token_id": ref_ids.get(exact_prefix),
                            "native_token_id": nat_ids.get(exact_prefix),
                            "ref_piece": ref_ids.get(exact_prefix).map(|&id| String::from_utf8_lossy(tokenizer.decode_token_bytes(id)).into_owned()),
                            "native_piece": nat_ids.get(exact_prefix).map(|&id| String::from_utf8_lossy(tokenizer.decode_token_bytes(id)).into_owned()),
                        }))
                    } else {
                        None
                    };
                    let mut full_seq = toks.clone();
                    full_seq.extend_from_slice(ref_ids);
                    native_eng.reset_state()?;
                    let (nat_end_logits, _) = native_eng.eval_logits(&full_seq)?;
                    let end_fid = compare_logits(ref_end_logits, &nat_end_logits);

                    traj_reports.push(json!({
                        "name": name,
                        "prompt_tokens": toks.len(),
                        "ref_generated_tokens": ref_ids.len(),
                        "native_generated_tokens": nat_ids.len(),
                        "exact_matching_prefix_len": exact_prefix,
                        "aligned_token_agreement": if max_len > 0 { matching_positions as f64 / max_len as f64 } else { 1.0 },
                        "first_divergence": first_div,
                        "teacher_forced_end_logits": {
                            "seq_len": full_seq.len(),
                            "max_abs_diff": end_fid.max_abs_diff,
                            "rmse": end_fid.rmse,
                            "kl_div_ref_to_native": end_fid.kl_div_ref_to_cand,
                            "top1_match": end_fid.top1_match,
                            "top5_overlap": end_fid.top5_overlap,
                            "top10_overlap": end_fid.top10_overlap,
                        },
                        "ref_text_preview": ref_text.chars().take(240).collect::<String>(),
                        "native_text_preview": nat_gen.text.chars().take(240).collect::<String>(),
                    }));
                }
            }

            json!({
                "suite": "fidelity",
                "tokenization_checks": tok_checks,
                "differential_logits_ref_vs_native": diff_logits,
                "autoregressive_trajectories_ref_vs_native": traj_reports,
            })
        }
        other => bail!("unknown eval suite '{other}' (expected: fidelity, context)"),
    };

    let text = serde_json::to_string_pretty(&report)?;
    if let Some(p) = out {
        std::fs::write(p, &text)?;
    }
    println!("{text}");
    Ok(())
}

fn build_context_edit_cases() -> Vec<(&'static str, Vec<ChatMessage>, Vec<ChatMessage>)> {
    let sys = ChatMessage::system("You are a local test assistant.");
    let u1 = ChatMessage::user("Inspect the repository and explain what main.rs does.");
    let a1 = ChatMessage::assistant("Running ls and cat.", None, Vec::new());
    let t1 = ChatMessage::tool(
        "src/main.rs: fn main() { println!(\"hello\"); }\n".repeat(40),
        None,
    );
    let a2 = ChatMessage::assistant("It prints hello.", None, Vec::new());
    let u2 = ChatMessage::user("Now add a unit test.");
    let a3 = ChatMessage::assistant("Added unit test in tests/basic.rs.", None, Vec::new());

    let full = vec![sys.clone(), u1.clone(), a1.clone(), t1.clone(), a2.clone()];
    let mut appended = full.clone();
    appended.push(u2.clone());

    let truncated_last = vec![sys.clone(), u1.clone(), a1.clone(), t1.clone()];
    let summarized_tool = vec![
        sys.clone(),
        u1.clone(),
        a1.clone(),
        ChatMessage::tool("[summary: main.rs prints hello]", None),
        a2.clone(),
    ];
    let edited_first_user = vec![
        sys.clone(),
        ChatMessage::user("Inspect the repo and rewrite main.rs in Python."),
        a1.clone(),
        t1.clone(),
        a2.clone(),
    ];
    let reordered_history = vec![
        sys.clone(),
        u1.clone(),
        t1.clone(),
        a1.clone(),
        a2.clone(),
    ];
    let restored_earlier_rev = vec![sys.clone(), u1.clone(), a1.clone()];
    let cross_qsa_block = vec![
        sys.clone(),
        u1.clone(),
        a1.clone(),
        ChatMessage::tool(
            format!(
                "X{}",
                "src/main.rs: fn main() { println!(\"hello\"); }\n".repeat(38)
            ),
            None,
        ),
        a2.clone(),
    ];
    let longer_before = vec![
        sys.clone(),
        u1.clone(),
        a1.clone(),
        t1.clone(),
        a2.clone(),
        u2.clone(),
        a3.clone(),
    ];
    let cross_ckpt_edit = vec![
        sys.clone(),
        u1.clone(),
        a1.clone(),
        t1.clone(),
        a2.clone(),
        ChatMessage::user("Now add both unit and integration tests."),
    ];
    let non_prefix_shift = vec![
        sys.clone(),
        u1.clone(),
        ChatMessage::assistant("Running ls and cat!", None, Vec::new()),
        t1.clone(),
        a2.clone(),
    ];

    vec![
        ("append_new_message", full.clone(), appended),
        ("remove_final_message", full.clone(), truncated_last),
        ("replace_large_log_with_summary", full.clone(), summarized_tool),
        ("edit_first_user_message", full.clone(), edited_first_user),
        ("reorder_historical_messages", full.clone(), reordered_history),
        ("restore_earlier_revision", full.clone(), restored_earlier_rev),
        ("edit_across_qsa_4tok_block_boundary", full.clone(), cross_qsa_block),
        ("edit_across_checkpoint_boundary", longer_before, cross_ckpt_edit),
        ("edit_causing_non_prefix_token_shift", full, non_prefix_shift),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doctor_parse_ldd_reports_bundled_host_missing_and_incompatible() {
        let sample = "\
\tlibllama.so.1 => /opt/rt/lib/libllama.so.1 (0x00007f0000001000)
\tlibcudart.so.13 => /usr/local/cuda/lib64/libcudart.so.13 (0x00007f0000002000)
\tlibcublas.so.13 => not found
/opt/rt/lib/libggml-cuda.so.1: /lib/x86_64-linux-gnu/libstdc++.so.6: version `GLIBCXX_3.4.32' not found (required by /opt/rt/lib/libggml-cuda.so.1)
";
        let (libs, missing, incompatible) = parse_ldd_output(sample, Some(Path::new("/opt/rt/lib")));
        assert_eq!(missing, vec!["libcublas.so.13"]);
        assert_eq!(incompatible.len(), 1);
        assert!(incompatible[0].contains("GLIBCXX_3.4.32"));
        assert_eq!(libs.len(), 3);
        assert_eq!(libs[0]["source"], "bundled");
        assert_eq!(libs[1]["source"], "host");
        assert_eq!(libs[2]["status"], "missing");
    }
}
