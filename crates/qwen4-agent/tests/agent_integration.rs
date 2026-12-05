use anyhow::Result;
use qwen4_agent::bash::{BashRequest, run_bash};
use qwen4_agent::harness::{AgentConfig, HarnessMode, run_agent_task};
use qwen4_agent::meter::MeterMode;
use qwen4_agent::session::SessionStore;
use qwen4_core::chat::{ChatMessage, ReasoningEffort};
use qwen4_core::engine::{
    BackendKind, CachePolicy, CheckpointSummary, EngineInfo, GenerateResult, InferenceEngine,
    ReconcileReport, SamplingParams, TurnMetrics,
};
use qwen4_core::gguf::GgufModel;
use qwen4_core::tokenizer::{Qwen4Tokenizer, longest_common_prefix};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

fn qwen4_shard1_path() -> PathBuf {
    std::env::var_os("RT_TEST_QWEN4_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into()))
                .join("models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")
        })
}

struct ScriptedEngine {
    replies: VecDeque<String>,
    active_tokens: Vec<u32>,
    checkpoints: Vec<(u64, Vec<u32>, String)>,
    next_id: u64,
    policy: CachePolicy,
}

impl ScriptedEngine {
    fn new(replies: Vec<&str>) -> Self {
        Self {
            replies: replies.into_iter().map(String::from).collect(),
            active_tokens: Vec::new(),
            checkpoints: Vec::new(),
            next_id: 1,
            policy: CachePolicy::CheckpointAware,
        }
    }
}

impl InferenceEngine for ScriptedEngine {
    fn info(&self) -> EngineInfo {
        EngineInfo {
            backend: BackendKind::NativeCuda,
            model_path: "scripted-test".into(),
            model_name: "scripted-test".into(),
            architecture: "qwen4exp".into(),
            quant: "Q4_K_M".into(),
            context_limit: 32768,
            n_ctx_train: 32768,
            has_chat_template: true,
            supports_tools: true,
            supports_thinking: true,
            supports_system_role: true,
            load_time_ms: 1.0,
            gpu_name: "Test".into(),
            vram_total_bytes: 32 * 1024 * 1024 * 1024,
            vram_used_bytes: 0,
            checkpoint_budget_bytes: 2 * 1024 * 1024 * 1024,
            cache_policy: self.policy,
        }
    }

    fn reconcile_and_prefill(&mut self, tokens: &[u32]) -> Result<ReconcileReport> {
        let prev = self.active_tokens.len();
        let cur = tokens.len();
        let common = longest_common_prefix(&self.active_tokens, tokens);
        let mut restored = 0usize;
        let mut ckpt_hit = false;

        if self.policy == CachePolicy::CheckpointAware {
            if common == prev && prev > 0 && cur >= prev {
                restored = prev;
            } else if let Some((_, ck_toks, _)) = self
                .checkpoints
                .iter()
                .filter(|(_, t, _)| t.len() <= common && t.len() < cur && t[..] == tokens[..t.len()])
                .max_by_key(|(_, t, _)| t.len())
            {
                restored = ck_toks.len();
                ckpt_hit = true;
            }
        }
        let replayed = cur.saturating_sub(restored);
        self.active_tokens = tokens.to_vec();
        Ok(ReconcileReport {
            previous_tokens: prev,
            current_tokens: cur,
            common_prefix_tokens: common,
            restored_checkpoint_tokens: restored,
            replayed_tokens: replayed,
            restore_ms: if ckpt_hit { 1.5 } else { 0.0 },
            replay_ms: replayed as f64 * 0.05,
            checkpoint_hit: ckpt_hit,
            fresh_prefill: restored == 0,
        })
    }

    fn generate(
        &mut self,
        tokens: &[u32],
        _sampling: &SamplingParams,
        _cancel: &Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32, &str),
    ) -> Result<GenerateResult> {
        let rec = self.reconcile_and_prefill(tokens)?;
        let reply = self.replies.pop_front().unwrap_or_else(|| "done</think>Finished.".into());
        on_token(1, &reply);
        Ok(GenerateResult {
            generated_token_ids: vec![1, 2, 3],
            text: reply,
            finish_reason: "stop".into(),
            reconcile: rec.clone(),
            metrics: TurnMetrics {
                backend: "scripted".into(),
                prompt_tokens: tokens.len(),
                cached_prefix_tokens: rec.restored_checkpoint_tokens,
                replayed_tokens: rec.replayed_tokens,
                newly_prefilled_tokens: rec.replayed_tokens,
                generated_tokens: 3,
                ttft_ms: 5.0,
                prefill_ms: rec.replay_ms,
                decode_ms: 2.0,
                restore_ms: rec.restore_ms,
                prefill_tok_per_s: 1000.0,
                decode_tok_per_s: 100.0,
                ..Default::default()
            },
        })
    }

    fn eval_logits(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, ReconcileReport)> {
        let rec = self.reconcile_and_prefill(tokens)?;
        Ok((vec![0.0; 16], rec))
    }

    fn save_checkpoint(&mut self, label: &str) -> Result<Option<CheckpointSummary>> {
        let id = self.next_id;
        self.next_id += 1;
        let len = self.active_tokens.len();
        self.checkpoints.push((id, self.active_tokens.clone(), label.to_string()));
        Ok(Some(CheckpointSummary {
            id,
            token_len: len,
            bytes: 66 * 1024 * 1024,
            label: label.to_string(),
            save_ms: 1.5,
            evicted_count: 0,
            evicted_bytes: 0,
        }))
    }

    fn list_checkpoints(&self) -> Vec<CheckpointSummary> {
        self.checkpoints
            .iter()
            .map(|(id, t, l)| CheckpointSummary {
                id: *id,
                token_len: t.len(),
                bytes: 66 * 1024 * 1024,
                label: l.clone(),
                save_ms: 0.0,
                evicted_count: 0,
                evicted_bytes: 0,
            })
            .collect()
    }

    fn reset_state(&mut self) -> Result<()> {
        self.active_tokens.clear();
        self.checkpoints.clear();
        Ok(())
    }

    fn set_cache_policy(&mut self, policy: CachePolicy) {
        self.policy = policy;
    }
}

#[test]
fn freehand_loop_bash_transcript_edit_and_rollback() {
    let p_buf = qwen4_shard1_path();
    let p = p_buf.as_path();
    if !p.is_file() {
        return;
    }
    let gguf = GgufModel::open_single_shard(p).unwrap();
    let tok = Qwen4Tokenizer::from_gguf(&gguf).unwrap();

    let tmp = std::env::temp_dir().join(format!("qwen4_agent_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let sess_dir = tmp.join("session");
    let ws_dir = tmp.join("workspace");
    let mut store = SessionStore::open_or_create(&sess_dir, Some(&ws_dir)).unwrap();

    // Turn 1: create artifact + emit verbose log
    // Turn 2: model edits its own $FREEHAND_TRANSCRIPT via python3 in bash to summarize the verbose tool message!
    // Turn 3: model writes malformed JSON to $FREEHAND_TRANSCRIPT -> must be rejected cleanly without losing history
    // Turn 4: model finishes without a tool call
    let edit_cmd = r#"python3 -c "import json, os; p=os.environ['FREEHAND_TRANSCRIPT']; d=json.load(open(p)); d['messages']=[m if m['role']!='tool' else {'role':'tool','content':'[summarized]'} for m in d['messages']]; open(p,'w').write(json.dumps(d))""#;
    let corrupt_cmd = r#"echo '{bad json' > "$FREEHAND_TRANSCRIPT""#;

    let mut eng = ScriptedEngine::new(vec![
        "Step 1</think><tool_call>\n<function=bash>\n<parameter=command>\necho 'FIXED_OK' > result.txt && seq 1 200\n</parameter>\n</function>\n</tool_call>",
        &format!("Step 2: prune verbose log</think><tool_call>\n<function=bash>\n<parameter=command>\n{edit_cmd}\n</parameter>\n</function>\n</tool_call>"),
        &format!("Step 3: corrupt edit test</think><tool_call>\n<function=bash>\n<parameter=command>\n{corrupt_cmd}\n</parameter>\n</function>\n</tool_call>"),
        "All done.</think>Created result.txt with FIXED_OK.",
    ]);

    let cfg = AgentConfig {
        harness: HarnessMode::Freehand,
        meter_mode: MeterMode::ComputeAware,
        reasoning_effort: ReasoningEffort::High,
        max_turns: 10,
        ..Default::default()
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let outcome = run_agent_task(&mut eng, &tok, &mut store, "Write FIXED_OK to result.txt", &cfg, &cancel, &mut |_| {}).unwrap();

    assert_eq!(outcome.status, "completed");
    assert_eq!(std::fs::read_to_string(ws_dir.join("result.txt")).unwrap().trim(), "FIXED_OK");
    // Exactly 1 accepted context edit (the valid python3 prune; the malformed edit was rejected!)
    assert_eq!(outcome.context_edits.len(), 1);
    assert!(outcome.context_edits[0].current_tokens < outcome.context_edits[0].previous_tokens);
    // Checkpoint save overhead (including unused checkpoints) MUST be billed into cumulative_infer_ms
    assert!(outcome.meter.checkpoint_saves >= 4);
    assert!(outcome.meter.cumulative_checkpoint_save_ms >= outcome.meter.checkpoint_saves as f64 * 1.5 - 1e-6);
    assert!(outcome.meter.cumulative_infer_ms >= outcome.meter.cumulative_checkpoint_save_ms);
    // Append-only events.jsonl preserved full history despite transcript rewrite
    let events_text = std::fs::read_to_string(&store.events_path).unwrap();
    assert!(events_text.contains("\"context_edit\""));
    assert!(events_text.contains("\"task_finish\""));

    // Verify revision restore and process-restart recovery
    let revs = store.list_revisions().unwrap();
    assert!(!revs.is_empty());
    std::fs::write(&store.transcript_path, b"truncated{").unwrap();
    let recovered = SessionStore::open_or_create(&sess_dir, Some(&ws_dir)).unwrap();
    assert!(!recovered.messages().is_empty());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn bash_timeout_reaps_process_group() {
    let tmp = std::env::temp_dir().join(format!("qwen4_bash_pg_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let cancel = Arc::new(AtomicBool::new(false));
    let res = run_bash(
        &BashRequest {
            command: "sleep 30 & sleep 30".into(),
            timeout_s: Some(1),
        },
        &tmp,
        &tmp,
        &tmp.join("transcript.json"),
        Some(5),
        4096,
        &cancel,
    )
    .unwrap();
    assert!(res.timed_out);
    assert!(res.elapsed_ms < 4000);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn transcript_restore_revision_works() {
    let tmp = std::env::temp_dir().join(format!("qwen4_rev_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let mut store = SessionStore::open_or_create(&tmp, None).unwrap();
    let mut doc = store.transcript().clone();
    doc.messages.push(ChatMessage::user("v1"));
    store.commit(doc).unwrap();
    let rev1 = store.revision();
    let mut doc2 = store.transcript().clone();
    doc2.messages.push(ChatMessage::user("v2"));
    store.commit(doc2).unwrap();
    assert_eq!(store.messages().len(), 2);
    store.restore_revision(rev1).unwrap();
    assert_eq!(store.messages().len(), 1);
    let _ = std::fs::remove_dir_all(&tmp);
}
