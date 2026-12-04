use anyhow::{Context, Result, bail};
use qwen4_core::chat::{ChatMessage, Role};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptDoc {
    pub version: u32,
    pub revision: u64,
    pub messages: Vec<ChatMessage>,
}

impl TranscriptDoc {
    pub fn new(messages: Vec<ChatMessage>) -> Self {
        Self {
            version: 1,
            revision: 1,
            messages,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.version != 1 {
            bail!("unsupported transcript version {} (expected 1)", self.version);
        }
        if self.messages.is_empty() {
            bail!("transcript messages array cannot be empty");
        }
        for (i, m) in self.messages.iter().enumerate() {
            if matches!(m.role, Role::Assistant) {
                for tc in &m.tool_calls {
                    if tc.name.trim().is_empty() {
                        bail!("message[{i}] has tool_call with empty name");
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub enum TranscriptCheck {
    Unchanged,
    Edited {
        previous: TranscriptDoc,
        proposed: TranscriptDoc,
    },
    Rejected {
        error: String,
    },
}

/// Manages `session/{transcript.json, events.jsonl, metrics.jsonl, workspace/}` with atomic
/// updates, revision snapshots, and strict separation of mutable context vs append-only trace.
pub struct SessionStore {
    pub session_dir: PathBuf,
    pub transcript_path: PathBuf,
    pub events_path: PathBuf,
    pub metrics_path: PathBuf,
    pub workspace_dir: PathBuf,
    state_dir: PathBuf,
    revisions_dir: PathBuf,
    last_good_path: PathBuf,
    current: TranscriptDoc,
    last_written_sha: String,
}

impl SessionStore {
    pub fn open_or_create(session_dir: &Path, workspace_override: Option<&Path>) -> Result<Self> {
        let workspace_dir = workspace_override
            .map(Path::to_path_buf)
            .unwrap_or_else(|| session_dir.join("workspace"));
        let state_dir = session_dir.join(".state");
        let revisions_dir = state_dir.join("revisions");
        fs::create_dir_all(session_dir)?;
        fs::create_dir_all(&workspace_dir)?;
        fs::create_dir_all(&revisions_dir)?;

        let transcript_path = session_dir.join("transcript.json");
        let events_path = session_dir.join("events.jsonl");
        let metrics_path = session_dir.join("metrics.jsonl");
        let last_good_path = state_dir.join("last_good.json");

        let (current, last_written_sha) = if transcript_path.is_file() {
            let bytes = fs::read(&transcript_path)?;
            match parse_transcript_bytes(&bytes) {
                Ok(doc) => {
                    let sha = sha256_hex(&bytes);
                    (doc, sha)
                }
                Err(_) if last_good_path.is_file() => {
                    // Recover cleanly after an interrupted/corrupted edit before restart
                    let good_bytes = fs::read(&last_good_path)?;
                    let doc = parse_transcript_bytes(&good_bytes)?;
                    atomic_write(&transcript_path, &good_bytes)?;
                    let sha = sha256_hex(&good_bytes);
                    (doc, sha)
                }
                Err(e) => return Err(e).context("corrupt transcript.json with no last_good backup"),
            }
        } else {
            let doc = TranscriptDoc::new(Vec::new());
            let bytes = serde_json::to_vec_pretty(&doc)?;
            atomic_write(&transcript_path, &bytes)?;
            atomic_write(&last_good_path, &bytes)?;
            let sha = sha256_hex(&bytes);
            (doc, sha)
        };

        Ok(Self {
            session_dir: session_dir.to_path_buf(),
            transcript_path,
            events_path,
            metrics_path,
            workspace_dir,
            state_dir,
            revisions_dir,
            last_good_path,
            current,
            last_written_sha,
        })
    }

    pub fn transcript(&self) -> &TranscriptDoc {
        &self.current
    }

    pub fn messages(&self) -> &[ChatMessage] {
        &self.current.messages
    }

    pub fn revision(&self) -> u64 {
        self.current.revision
    }

    /// Detects whether `transcript.json` was modified externally (e.g. by the model via Bash).
    /// Malformed or incomplete edits never corrupt `last_good.json`; the last valid file is restored
    /// and a `Rejected` error is returned so the runtime can inform the model.
    pub fn check_for_external_edit(&mut self) -> Result<TranscriptCheck> {
        let bytes = match fs::read(&self.transcript_path) {
            Ok(b) => b,
            Err(e) => {
                // Restore last good if transcript was accidentally deleted
                self.restore_last_good()?;
                return Ok(TranscriptCheck::Rejected {
                    error: format!("transcript.json unreadable ({e}); restored last valid revision {}", self.current.revision),
                });
            }
        };
        let disk_sha = sha256_hex(&bytes);
        if disk_sha == self.last_written_sha {
            return Ok(TranscriptCheck::Unchanged);
        }

        match parse_transcript_bytes(&bytes) {
            Ok(mut proposed) => {
                if let Err(e) = proposed.validate() {
                    self.restore_last_good()?;
                    return Ok(TranscriptCheck::Rejected {
                        error: format!("invalid transcript schema: {e}; restored revision {}", self.current.revision),
                    });
                }
                let previous = self.current.clone();
                proposed.revision = previous.revision + 1;
                Ok(TranscriptCheck::Edited { previous, proposed })
            }
            Err(e) => {
                self.restore_last_good()?;
                Ok(TranscriptCheck::Rejected {
                    error: format!("malformed transcript JSON: {e}; restored revision {}", self.current.revision),
                })
            }
        }
    }

    /// Commits a new transcript state atomically, archiving the revision snapshot.
    pub fn commit(&mut self, mut doc: TranscriptDoc) -> Result<()> {
        if doc.revision <= self.current.revision {
            doc.revision = self.current.revision + 1;
        }
        let bytes = serde_json::to_vec_pretty(&doc)?;
        atomic_write(&self.last_good_path, &bytes)?;
        atomic_write(&self.transcript_path, &bytes)?;
        let rev_path = self.revisions_dir.join(format!("rev_{:04}.json", doc.revision));
        atomic_write(&rev_path, &bytes)?;
        self.last_written_sha = sha256_hex(&bytes);
        self.current = doc;
        Ok(())
    }

    pub fn push_message(&mut self, msg: ChatMessage) -> Result<()> {
        let mut next = self.current.clone();
        next.messages.push(msg);
        next.revision = self.current.revision + 1;
        let bytes = serde_json::to_vec_pretty(&next)?;
        atomic_write(&self.last_good_path, &bytes)?;
        atomic_write(&self.transcript_path, &bytes)?;
        self.last_written_sha = sha256_hex(&bytes);
        self.current = next;
        Ok(())
    }

    /// Restores a previously saved revision number into `transcript.json`.
    pub fn restore_revision(&mut self, revision: u64) -> Result<TranscriptDoc> {
        let rev_path = self.revisions_dir.join(format!("rev_{revision:04}.json"));
        let bytes = fs::read(&rev_path)
            .with_context(|| format!("revision {revision} not found at {}", rev_path.display()))?;
        let mut doc = parse_transcript_bytes(&bytes)?;
        doc.revision = self.current.revision + 1;
        self.commit(doc.clone())?;
        Ok(doc)
    }

    pub fn list_revisions(&self) -> Result<Vec<u64>> {
        let mut revs = Vec::new();
        for entry in fs::read_dir(&self.revisions_dir)? {
            let entry = entry?;
            let name = entry.file_name();
            if let Some(s) = name.to_str() {
                if let Some(num) = s.strip_prefix("rev_").and_then(|x| x.strip_suffix(".json")) {
                    if let Ok(r) = num.parse::<u64>() {
                        revs.push(r);
                    }
                }
            }
        }
        revs.sort_unstable();
        Ok(revs)
    }

    fn restore_last_good(&mut self) -> Result<()> {
        let bytes = serde_json::to_vec_pretty(&self.current)?;
        atomic_write(&self.transcript_path, &bytes)?;
        atomic_write(&self.last_good_path, &bytes)?;
        self.last_written_sha = sha256_hex(&bytes);
        Ok(())
    }

    pub fn append_event(&self, event: &Value) -> Result<()> {
        append_jsonl(&self.events_path, event)
    }

    pub fn append_metric(&self, metric: &Value) -> Result<()> {
        append_jsonl(&self.metrics_path, metric)
    }

    pub fn state_dir(&self) -> &Path {
        &self.state_dir
    }
}

/// Accepts either `{ "version": 1, "revision": N, "messages": [...] }` or a bare JSON array `[...]`
/// so model-written edits using simple jq/python scripts remain ergonomic while strictly typed.
pub fn parse_transcript_bytes(bytes: &[u8]) -> Result<TranscriptDoc> {
    let val: Value = serde_json::from_slice(bytes)?;
    if val.is_array() {
        let messages: Vec<ChatMessage> = serde_json::from_value(val)?;
        Ok(TranscriptDoc {
            version: 1,
            revision: 1,
            messages,
        })
    } else {
        let doc: TranscriptDoc = serde_json::from_value(val)?;
        Ok(doc)
    }
}

pub fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let pid = std::process::id();
    let tmp = path.with_extension(format!("tmp.{pid}"));
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

fn append_jsonl(path: &Path, value: &Value) -> Result<()> {
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    serde_json::to_writer(&mut f, value)?;
    f.write_all(b"\n")?;
    f.flush()?;
    Ok(())
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_malformed_json_without_corrupting_session() {
        let dir = std::env::temp_dir().join(format!("qwen4_sess_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut store = SessionStore::open_or_create(&dir, None).unwrap();
        store.push_message(ChatMessage::user("hello")).unwrap();
        assert_eq!(store.messages().len(), 1);

        // Simulate corrupt/truncated write
        fs::write(&store.transcript_path, b"{not valid json").unwrap();
        match store.check_for_external_edit().unwrap() {
            TranscriptCheck::Rejected { error } => assert!(error.contains("malformed")),
            other => panic!("expected Rejected, got {other:?}"),
        }
        // Disk file was restored cleanly
        assert_eq!(store.messages().len(), 1);
        assert!(matches!(
            store.check_for_external_edit().unwrap(),
            TranscriptCheck::Unchanged
        ));
        let _ = fs::remove_dir_all(&dir);
    }
}
