use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use qwen4_agent::harness::{AgentConfig, AgentEvent, HarnessMode, run_agent_task};
use qwen4_agent::meter::MeterMode;
use qwen4_agent::session::SessionStore;
use qwen4_core::chat::{ChatMessage, ReasoningEffort, parse_qwen4_output};
use qwen4_core::engine::{CachePolicy, InferenceEngine, SamplingParams, query_gpu_memory};
use qwen4_core::gguf::GgufModel;
use qwen4_core::llama_ref::LlamaRefEngine;
use qwen4_core::native::NativeCudaEngine;
use qwen4_core::sampler::compare_logits;
use qwen4_core::tokenizer::Qwen4Tokenizer;
use qwen4_tui::{TuiOptions, WorkspaceMode, run_tui};
use serde_json::{Value, json};
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliBackend {
    /// Default persistent llama.cpp stdio worker backend
    LlamaRef,
    /// Experimental Rust-native CUDA/Blackwell backend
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
#[command(name = "qwen4-rt", version, about = "Minimal, cache-aware local Qwen4-35B-A3B inference & Freehand runtime")]
struct Cli {
    /// Path to Qwen4-35B-A3B GGUF (shard 1 for split GGUFs)
    #[arg(short = 'm', long, global = true)]
    model: Option<PathBuf>,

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

    /// Reasoning effort
    #[arg(long, value_enum, default_value = "high", global = true)]
    effort: CliEffort,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// List discovered local GGUF models
    Models {
        #[arg(long)]
        json: bool,
    },
    /// Inspect GGUF metadata, Qwen4 architecture params, and memory footprint breakdown
    Inspect {
        path: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Interactive single/multi-turn chat (no shell access)
    Chat {
        #[arg(long)]
        session: Option<PathBuf>,
        #[arg(long, default_value_t = 1024)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
    },
    /// Run the Freehand (or ablation) Bash agent loop
    Agent {
        #[arg(long)]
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
        #[arg(long)]
        jsonl: bool,
    },
    /// Controlled inference performance benchmark
    Bench {
        #[arg(long)]
        json: bool,
        #[arg(long, default_value_t = 64)]
        gen_tokens: usize,
        #[arg(long, value_delimiter = ',', default_values_t = vec![128, 512, 2048, 8192])]
        prompt_lens: Vec<usize>,
    },
    /// Run evaluation suites: fidelity, context, or agent
    Eval {
        #[arg(long)]
        suite: String,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Environment, GPU, toolchain, and checkpoint diagnostics
    Doctor {
        #[arg(long)]
        json: bool,
    },
}

fn default_model_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("QWEN4_MODEL_PATH") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/home/b4ph".into());
    let cand = PathBuf::from(home)
        .join("models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf");
    if cand.is_file() {
        return Some(cand);
    }
    None
}

fn resolve_model_path(cli_model: Option<PathBuf>) -> Result<PathBuf> {
    cli_model
        .or_else(default_model_path)
        .context("no model path supplied (-m) and default Qwen4-35B-A3B Q4_K_M GGUF not found")
}

fn build_engine(
    cli: &Cli,
    model_path: &Path,
) -> Result<(Box<dyn InferenceEngine>, Arc<Qwen4Tokenizer>)> {
    let gguf = GgufModel::open(model_path)?;
    let tokenizer = Arc::new(Qwen4Tokenizer::from_gguf(&gguf)?);
    let policy: CachePolicy = cli.cache_policy.into();
    let budget = cli.ckpt_budget_mb * 1024 * 1024;
    let engine: Box<dyn InferenceEngine> = match cli.backend {
        CliBackend::LlamaRef => {
            let worker = LlamaRefEngine::default_worker_path();
            Box::new(LlamaRefEngine::spawn(
                &worker,
                model_path,
                cli.ctx,
                999,
                policy,
                budget,
            )?)
        }
        CliBackend::NativeCuda => {
            Box::new(NativeCudaEngine::load(model_path, cli.ctx, policy, budget)?)
        }
    };
    Ok((engine, tokenizer))
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        None => {
            // Launching executable without arguments opens the terminal workspace (PRD Section 11)
            let model_path = resolve_model_path(cli.model.clone())?;
            let (engine, tokenizer) = build_engine(&cli, &model_path)?;
            let sess_dir = PathBuf::from("./session");
            let session = SessionStore::open_or_create(&sess_dir, None)?;
            let opts = TuiOptions {
                reasoning_effort: cli.effort.into(),
                initial_mode: WorkspaceMode::Agent,
                harness: HarnessMode::FreehandNoEdit,
                meter_mode: MeterMode::Basic,
                ..Default::default()
            };
            run_tui(engine, tokenizer, session, opts)
        }
        Some(Commands::Models { json: as_json }) => cmd_models(as_json),
        Some(Commands::Inspect { ref path, json: as_json }) => cmd_inspect(path, as_json),
        Some(Commands::Doctor { json: as_json }) => cmd_doctor(&cli, as_json),
        Some(Commands::Run {
            stdin,
            ref prompt,
            max_tokens,
            temperature,
            seed,
            json: as_json,
        }) => {
            let model_path = resolve_model_path(cli.model.clone())?;
            let (mut engine, tokenizer) = build_engine(&cli, &model_path)?;
            let text = if stdin {
                let mut buf = String::new();
                io::stdin().read_to_string(&mut buf)?;
                buf
            } else {
                prompt.clone().context("provide --prompt or --stdin")?
            };
            let effort: ReasoningEffort = cli.effort.into();
            let msgs = vec![ChatMessage::user(text)];
            let toks = tokenizer.encode_chat(&msgs, &[], effort, true, true)?;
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
                let parsed = parse_qwen4_output(&res.text, effort).ok();
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "backend": engine.info().backend.label(),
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
            ref session,
            max_tokens,
            temperature,
        }) => {
            let model_path = resolve_model_path(cli.model.clone())?;
            let (mut engine, tokenizer) = build_engine(&cli, &model_path)?;
            let sess_dir = session.clone().unwrap_or_else(|| PathBuf::from("./session"));
            let mut store = SessionStore::open_or_create(&sess_dir, None)?;
            let effort: ReasoningEffort = cli.effort.into();
            let cancel = Arc::new(AtomicBool::new(false));
            let stdin = io::stdin();
            eprintln!(
                "[chat] backend={} ctx={} effort={} (type 'exit' to quit)",
                engine.info().backend.label(),
                engine.info().context_limit,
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
                let toks = tokenizer.encode_chat(store.messages(), &[], effort, true, true)?;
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
                let parsed = parse_qwen4_output(&res.text, effort).ok();
                store.push_message(ChatMessage::assistant(
                    parsed.as_ref().map(|p| p.content.clone()).unwrap_or_else(|| res.text.clone()),
                    parsed.and_then(|p| if p.reasoning.is_empty() { None } else { Some(p.reasoning) }),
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
            let model_path = resolve_model_path(cli.model.clone())?;
            let (mut engine, tokenizer) = build_engine(&cli, &model_path)?;
            let sess_dir = session
                .clone()
                .unwrap_or_else(|| workspace.join(".qwen4_session"));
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
            let outcome = run_agent_task(
                engine.as_mut(),
                &tokenizer,
                &mut store,
                &task_text,
                &cfg,
                &cancel,
                &mut |ev| {
                    if !as_json {
                        match ev {
                            AgentEvent::TurnStart { turn, revision, prompt_tokens } => {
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
                        "backend": engine.info().backend.label(),
                        "harness": cfg.harness,
                        "cache_policy": engine.info().cache_policy,
                        "meter_mode": cfg.meter_mode,
                        "outcome": outcome,
                    }))?
                );
            } else {
                println!("{}", outcome.final_reply);
            }
            Ok(())
        }
        Some(Commands::Worker { .. }) => {
            let model_path = resolve_model_path(cli.model.clone())?;
            let (mut engine, tokenizer) = build_engine(&cli, &model_path)?;
            run_jsonl_worker(engine.as_mut(), &tokenizer, cli.effort.into())
        }
        Some(Commands::Bench {
            json: as_json,
            gen_tokens,
            ref prompt_lens,
        }) => {
            let model_path = resolve_model_path(cli.model.clone())?;
            let (mut engine, tokenizer) = build_engine(&cli, &model_path)?;
            cmd_bench(engine.as_mut(), &tokenizer, prompt_lens, gen_tokens, as_json)
        }
        Some(Commands::Eval { ref suite, ref out }) => {
            let model_path = resolve_model_path(cli.model.clone())?;
            cmd_eval(&cli, &model_path, suite, out.as_deref())
        }
    }
}

fn cmd_models(as_json: bool) -> Result<()> {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/home/b4ph".into());
    let root = PathBuf::from(home).join("models");
    let mut found = Vec::new();
    if root.is_dir() {
        for entry in std::fs::read_dir(&root)? {
            let p = entry?.path();
            if p.is_dir() {
                for sub in std::fs::read_dir(&p)? {
                    let sp = sub?.path();
                    if let Some(name) = sp.file_name().and_then(|s| s.to_str()) {
                        if name.ends_with(".gguf") && (!name.contains("-of-") || name.contains("-00001-of-")) {
                            found.push(sp.display().to_string());
                        }
                    }
                }
            }
        }
    }
    if as_json {
        println!("{}", serde_json::to_string_pretty(&json!({"models": found}))?);
    } else {
        for m in found {
            println!("{m}");
        }
    }
    Ok(())
}

fn cmd_inspect(path: &Path, as_json: bool) -> Result<()> {
    let gguf = GgufModel::open(path)?;
    let hp = gguf.qwen4_hparams()?;
    let mem = gguf.memory_footprint()?;
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "shards": gguf.shard_paths.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
                "gguf_version": gguf.version,
                "tensor_count": gguf.tensors.len(),
                "hparams": hp,
                "memory_footprint": mem,
            }))?
        );
    } else {
        println!("Model: {} ({} shards, {} tensors)", hp.architecture, gguf.shard_paths.len(), gguf.tensors.len());
        println!("Layers: {} ({} DeltaNet, {} QSA), n_embd={}, hc={}, experts={}/{}",
            hp.n_layer,
            hp.is_recurrent_layer.iter().filter(|&&b| b).count(),
            hp.is_recurrent_layer.iter().filter(|&&b| !b).count(),
            hp.n_embd, hp.hc_count, hp.n_expert_used, hp.n_expert);
        println!("GPU-resident weights: {:.2} GiB | Host PLE mmap: {:.2} GiB | Recurrent state: {:.1} MiB | Est VRAM @ 32K: {:.2} GiB (fits 32GB={})",
            mem.gpu_resident_weights_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            mem.host_mmap_weights_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            mem.recurrent_state_bytes as f64 / (1024.0 * 1024.0),
            mem.estimated_vram_at_32k_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            mem.fits_32gb_vram);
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
        // Catch version/ABI incompatibility messages emitted by ld.so / ldd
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
                    .map(|dir| Path::new(&target).starts_with(dir))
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
    match std::process::Command::new("ldd").arg(bin_path).output() {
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
            // Verify CUDA runtime SONAME family consistency (expect CUDA 13.x runtime if CUDA libs present)
            let cuda_sonames: Vec<&str> = libs
                .iter()
                .filter_map(|l| l.get("soname").and_then(Value::as_str))
                .filter(|s| s.starts_with("libcudart.so.") || s.starts_with("libcublas.so.") || s.starts_with("libcublasLt.so."))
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

fn cmd_doctor(cli: &Cli, as_json: bool) -> Result<()> {
    let (gpu_name, vram_used, vram_total) = query_gpu_memory();
    let model = cli.model.clone().or_else(default_model_path);
    let worker = LlamaRefEngine::default_worker_path();
    let current_exe = std::env::current_exe().ok();
    let bundled_lib_dir = current_exe
        .as_ref()
        .and_then(|p| p.parent())
        .map(|d| d.join("lib"))
        .filter(|d| d.is_dir());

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

    // Detect distribution profile from bundled library layout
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
        "default_model": model.as_ref().map(|p| p.display().to_string()),
        "model_exists": model.as_ref().map(|p| p.is_file()).unwrap_or(false),
        "llama_ref_worker": worker.display().to_string(),
        "llama_ref_worker_exists": worker.is_file(),
        "native_cuda_compiled": qwen4_core::native::is_cuda_compiled(),
        "missing_libraries": missing_all,
        "incompatible_libraries": incompatible_all,
        "diagnostics": diagnostics,
        "dependencies": {
            "qwen4_rt": rt_deps,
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
    tokenizer: &Qwen4Tokenizer,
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
                writeln!(stdout, "{}", json!({"version":1,"type":"error","error":format!("invalid json: {e}")}))?;
                stdout.flush()?;
                continue;
            }
        };
        let req_id = req.get("request_id").and_then(Value::as_str).unwrap_or("").to_string();
        let rtype = req.get("type").and_then(Value::as_str).unwrap_or("");

        match rtype {
            "shutdown" => break,
            "reset" => {
                engine.reset_state()?;
                writeln!(stdout, "{}", json!({"version":1,"type":"ok","request_id":req_id}))?;
                stdout.flush()?;
            }
            "checkpoint" => {
                let label = req.get("label").and_then(Value::as_str).unwrap_or("manual");
                let ck = engine.save_checkpoint(label)?;
                writeln!(stdout, "{}", json!({"version":1,"type":"checkpoint","request_id":req_id,"checkpoint":ck}))?;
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
                let toks = tokenizer.encode_chat(&msgs, &[], default_effort, true, true)?;
                let sampling = SamplingParams {
                    temperature: req.get("temperature").and_then(Value::as_f64).unwrap_or(0.0) as f32,
                    top_p: req.get("top_p").and_then(Value::as_f64).unwrap_or(0.95) as f32,
                    top_k: req.get("top_k").and_then(Value::as_u64).unwrap_or(20) as usize,
                    seed: req.get("seed").and_then(Value::as_u64).unwrap_or(42),
                    max_tokens: req.get("max_tokens").and_then(Value::as_u64).unwrap_or(512) as usize,
                };
                writeln!(stdout, "{}", json!({"version":1,"type":"start","request_id":req_id}))?;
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
                        let parsed = parse_qwen4_output(&gen_res.text, default_effort).ok();
                        writeln!(
                            stdout,
                            "{}",
                            json!({
                                "version": 1,
                                "type": "done",
                                "request_id": req_id,
                                "finish_reason": gen_res.finish_reason,
                                "tool_calls": parsed.as_ref().map(|p| &p.tool_calls),
                                "reconcile": gen_res.reconcile,
                                "metrics": gen_res.metrics,
                            })
                        )?;
                        stdout.flush()?;
                    }
                    Err(e) => {
                        writeln!(stdout, "{}", json!({"version":1,"type":"error","request_id":req_id,"error":e.to_string()}))?;
                        stdout.flush()?;
                    }
                }
            }
            other => {
                writeln!(stdout, "{}", json!({"version":1,"type":"error","request_id":req_id,"error":format!("unknown request type: {other}")}))?;
                stdout.flush()?;
            }
        }
    }
    Ok(())
}

fn cmd_bench(
    engine: &mut dyn InferenceEngine,
    tokenizer: &Qwen4Tokenizer,
    prompt_lens: &[usize],
    gen_tokens: usize,
    as_json: bool,
) -> Result<()> {
    let base_text = "The quick brown fox jumps over the lazy dog while testing Qwen4 sparse attention and Gated DeltaNet recurrent state throughput. ";
    let base_toks = tokenizer.encode_ordinary(base_text)?;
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
    let cold_res = engine.generate(&warmup_prompt, &SamplingParams::greedy(4), &cancel, &mut |_, _| {})?;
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
        rows.push(json!({
            "prompt_len": plen,
            "gen_tokens": res.metrics.generated_tokens,
            "ttft_ms": res.metrics.ttft_ms,
            "prefill_ms": res.metrics.prefill_ms,
            "prefill_tok_per_s": res.metrics.prefill_tok_per_s,
            "decode_ms": res.metrics.decode_ms,
            "decode_tok_per_s": res.metrics.decode_tok_per_s,
            "p50_itl_ms": p50_itl_ms,
            "p95_itl_ms": p95_itl_ms,
            "ipc_overhead_ms": res.metrics.ipc_overhead_ms,
            "wall_ms": wall_ms,
            "vram_used_bytes": res.metrics.vram_used_bytes,
            "ram_rss_bytes": res.metrics.ram_rss_bytes,
        }));
    }

    let report = json!({
        "backend": engine.info().backend.label(),
        "gpu": engine.info().gpu_name,
        "gpu_synced": true,
        "load_time_ms": engine.info().load_time_ms,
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
    let gguf = GgufModel::open(model_path)?;
    let tokenizer = Qwen4Tokenizer::from_gguf(&gguf)?;
    let policy: CachePolicy = cli.cache_policy.into();
    let budget = cli.ckpt_budget_mb * 1024 * 1024;
    let worker = LlamaRefEngine::default_worker_path();

    let report = match suite {
        "context" => {
            // Deterministic context-edit reconstruction correctness & microbenchmark suite (PRD 8.6 & 15.3)
            let mut engine: Box<dyn InferenceEngine> = match cli.backend {
                CliBackend::LlamaRef => {
                    Box::new(LlamaRefEngine::spawn(&worker, model_path, cli.ctx, 999, policy, budget)?)
                }
                CliBackend::NativeCuda => {
                    Box::new(NativeCudaEngine::load(model_path, cli.ctx, policy, budget)?)
                }
            };
            let backend_label = engine.info().backend.label().to_string();
            let mut results = Vec::new();
            let cases = build_context_edit_cases();

            for (name, history_before, history_after) in cases {
                // Prior state represents the completed conversation BEFORE the edit/append
                // (add_generation_prompt = false), so pure appends hit OrdinaryPrefix directly
                // without an artificial dangling generation-prompt mismatch!
                let toks_before = tokenizer.encode_chat(&history_before, &[], ReasoningEffort::Off, true, false)?;
                let toks_after = tokenizer.encode_chat(&history_after, &[], ReasoningEffort::Off, true, true)?;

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
                    let prefix_toks = tokenizer.encode_chat(
                        &history_before[..k],
                        &[],
                        ReasoningEffort::Off,
                        true,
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
                "ckpt_budget_bytes": budget,
                "cases": results,
            })
        }
        "fidelity" => {
            // Tokenization agreement + differential logits comparison (pinned llama.cpp vs native CUDA)
            let mut ref_eng = LlamaRefEngine::spawn(&worker, model_path, cli.ctx, 999, CachePolicy::FreshPrefill, budget)?;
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

            // Long autoregressive greedy trajectories (128 tokens) to measure quantization-induced
            // MoE routing divergence between FP32-activation native CUDA and Q8_1-activation llama.cpp.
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

            // Drop reference engine before loading native CUDA weights so both don't share 32GB VRAM at once!
            drop(ref_eng);

            let mut traj_reports = Vec::new();
            if qwen4_core::native::is_cuda_compiled() {
                let mut native_eng = NativeCudaEngine::load(model_path, cli.ctx, CachePolicy::FreshPrefill, budget)?;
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
                    let nat_gen = native_eng.generate(toks, &traj_sampling, &cancel, &mut |_, _| {})?;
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
                    // Teacher-forced end-of-trajectory logit comparison along the reference path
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
        other => bail!("unknown eval suite '{other}' (expected: fidelity, context, agent)"),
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
    let t1 = ChatMessage::tool("src/main.rs: fn main() { println!(\"hello\"); }\n".repeat(40), None);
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
    // Crosses 4-token QSA block boundary (shifts length by +1, +2, +3 tokens in middle message)
    let cross_qsa_block = vec![
        sys.clone(),
        u1.clone(),
        a1.clone(),
        ChatMessage::tool(
            format!("X{}", "src/main.rs: fn main() { println!(\"hello\"); }\n".repeat(38)),
            None,
        ),
        a2.clone(),
    ];
    // Multi-turn history where edit hits an intermediate checkpoint boundary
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
    // Non-prefix token shift caused by editing a single character right inside the middle message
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
\tlibllama.so.1 => /opt/qwen4/lib/libllama.so.1 (0x00007f0000001000)
\tlibcudart.so.13 => /usr/local/cuda/lib64/libcudart.so.13 (0x00007f0000002000)
\tlibcublas.so.13 => not found
/opt/qwen4/lib/libggml-cuda.so.1: /lib/x86_64-linux-gnu/libstdc++.so.6: version `GLIBCXX_3.4.32' not found (required by /opt/qwen4/lib/libggml-cuda.so.1)
";
        let (libs, missing, incompatible) = parse_ldd_output(sample, Some(Path::new("/opt/qwen4/lib")));
        assert_eq!(missing, vec!["libcublas.so.13"]);
        assert_eq!(incompatible.len(), 1);
        assert!(incompatible[0].contains("GLIBCXX_3.4.32"));
        assert_eq!(libs.len(), 3);
        assert_eq!(libs[0]["source"], "bundled");
        assert_eq!(libs[1]["source"], "host");
        assert_eq!(libs[2]["status"], "missing");
    }
}
