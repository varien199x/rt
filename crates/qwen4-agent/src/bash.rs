use anyhow::{Context, Result};
use qwen4_core::chat::ToolSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::unix::process::CommandExt;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BashRequest {
    pub command: String,
    #[serde(default)]
    pub timeout_s: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BashResult {
    pub stdout: String,
    pub stderr: String,
    pub exit_code: i32,
    pub elapsed_ms: u64,
    pub timed_out: bool,
    pub cancelled: bool,
    pub truncated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub full_output_path: Option<String>,
}

/// The single model-facing Bash tool schema (PRD Section 9.2).
pub fn bash_tool_schema() -> ToolSchema {
    ToolSchema {
        name: "bash".to_string(),
        description: "Run a bash command (bash -lc) in the session workspace. Returns JSON with stdout, stderr, exit_code, elapsed_ms, and timed_out. You set timeout_s within the remaining task budget. For detached jobs, redirect output to a log file and background it.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command to run with bash -lc"
                },
                "timeout_s": {
                    "type": "integer",
                    "description": "Timeout in seconds (optional; bounded by remaining task budget)"
                }
            },
            "required": ["command"],
            "additionalProperties": false
        }),
    }
}

/// Executes a bash command in its own process group so cancellation or timeout reliably
/// terminates all descendant processes without blocking terminal responsiveness.
pub fn run_bash(
    req: &BashRequest,
    workdir: &Path,
    session_dir: &Path,
    transcript_path: &Path,
    remaining_budget_s: Option<u64>,
    max_output_chars: usize,
    cancel: &Arc<AtomicBool>,
) -> Result<BashResult> {
    std::fs::create_dir_all(workdir)?;
    std::fs::create_dir_all(session_dir)?;
    let default_timeout = 120u64;
    let mut timeout_s = req.timeout_s.unwrap_or(default_timeout).clamp(1, 86_400);
    if let Some(rem) = remaining_budget_s {
        timeout_s = timeout_s.min(rem.max(1));
    }

    let sandbox_mode = std::env::var("QWEN4_SANDBOX").unwrap_or_default();
    let mut cmd = if sandbox_mode == "bwrap" {
        let ws_canon = std::fs::canonicalize(workdir).unwrap_or_else(|_| workdir.to_path_buf());
        let sess_canon = std::fs::canonicalize(session_dir).unwrap_or_else(|_| session_dir.to_path_buf());
        let tr_canon = sess_canon.join(
            transcript_path
                .file_name()
                .unwrap_or_else(|| std::ffi::OsStr::new("transcript.json")),
        );
        // Isolate editable model context (`transcript.json`) from execution traces, metrics, and
        // internal `.state/` snapshots: ensure targets exist on host without truncating, then
        // mask them inside the bwrap mount namespace with `/dev/null` (read-only) and empty tmpfs.
        let events_host = sess_canon.join("events.jsonl");
        let metrics_host = sess_canon.join("metrics.jsonl");
        let state_host = sess_canon.join(".state");
        let _ = std::fs::OpenOptions::new().create(true).append(true).open(&events_host);
        let _ = std::fs::OpenOptions::new().create(true).append(true).open(&metrics_host);
        let _ = std::fs::create_dir_all(&state_host);

        let mut c = Command::new("bwrap");
        c.args([
            "--unshare-all",
            "--die-with-parent",
            "--proc", "/proc",
            "--dev", "/dev",
            "--tmpfs", "/tmp",
            "--ro-bind", "/usr", "/usr",
            "--symlink", "usr/bin", "/bin",
            "--symlink", "usr/sbin", "/sbin",
            "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64",
            "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
            "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
            "--ro-bind-try", "/etc/passwd", "/etc/passwd",
            "--ro-bind-try", "/etc/group", "/etc/group",
            "--bind",
        ])
        .arg(&ws_canon)
        .arg(&ws_canon)
        .arg("--bind")
        .arg(&sess_canon)
        .arg(&sess_canon)
        .arg("--ro-bind")
        .arg("/dev/null")
        .arg(&events_host)
        .arg("--ro-bind")
        .arg("/dev/null")
        .arg(&metrics_host)
        .arg("--tmpfs")
        .arg(&state_host)
        .arg("--chdir")
        .arg(&ws_canon)
        .arg("--clearenv")
        .args(["--setenv", "PATH", "/usr/bin:/bin"])
        .arg("--setenv").arg("HOME").arg(&ws_canon)
        .args(["--setenv", "TMPDIR", "/tmp"])
        .arg("--setenv").arg("FREEHAND_SESSION").arg(&sess_canon)
        .arg("--setenv").arg("FREEHAND_TRANSCRIPT").arg(&tr_canon)
        .args(["--", "bash", "-lc"])
        .arg(&req.command)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
        c
    } else if !sandbox_mode.is_empty() && sandbox_mode != "none" {
        anyhow::bail!("unsupported QWEN4_SANDBOX mode '{sandbox_mode}' (expected 'bwrap' or 'none')");
    } else {
        let mut c = Command::new("bash");
        c.arg("-lc")
            .arg(&req.command)
            .current_dir(workdir)
            .env("FREEHAND_SESSION", session_dir)
            .env("FREEHAND_TRANSCRIPT", transcript_path)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        c
    };

    #[cfg(unix)]
    unsafe {
        cmd.pre_exec(|| {
            // New process group / session so SIGKILL to -pid reaps all descendants.
            libc::setsid();
            Ok(())
        });
    }

    let start = Instant::now();
    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to spawn bash for command: {}", req.command))?;
    let pid = child.id() as i32;

    let mut out_pipe = child.stdout.take().context("missing stdout pipe")?;
    let mut err_pipe = child.stderr.take().context("missing stderr pipe")?;

    let out_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = out_pipe.read_to_end(&mut buf);
        buf
    });
    let err_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = err_pipe.read_to_end(&mut buf);
        buf
    });

    let deadline = start + Duration::from_secs(timeout_s);
    let mut timed_out = false;
    let mut cancelled = false;
    let mut exit_code = -1;

    loop {
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            kill_process_group(pid, &mut child);
            break;
        }
        if let Some(status) = child.try_wait()? {
            exit_code = status.code().unwrap_or(-1);
            break;
        }
        if Instant::now() >= deadline {
            timed_out = true;
            kill_process_group(pid, &mut child);
            break;
        }
        thread::sleep(Duration::from_millis(15));
    }

    let _ = child.wait();
    let elapsed_ms = start.elapsed().as_millis() as u64;

    let raw_stdout = out_handle.join().unwrap_or_default();
    let raw_stderr = err_handle.join().unwrap_or_default();
    let full_stdout = String::from_utf8_lossy(&raw_stdout).into_owned();
    let full_stderr = String::from_utf8_lossy(&raw_stderr).into_owned();

    let (stdout, out_trunc) = truncate_middle(&full_stdout, max_output_chars);
    let (stderr, err_trunc) = truncate_middle(&full_stderr, max_output_chars / 2);
    let truncated = out_trunc || err_trunc;

    let full_output_path = if truncated {
        let log_dir = session_dir.join("outputs");
        let _ = std::fs::create_dir_all(&log_dir);
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let p = log_dir.join(format!("bash_{ts}.log"));
        let combined = format!(
            "$ {}\n--- STDOUT ---\n{}\n--- STDERR ---\n{}\n",
            req.command, full_stdout, full_stderr
        );
        let _ = std::fs::write(&p, combined);
        Some(p.display().to_string())
    } else {
        None
    };

    Ok(BashResult {
        stdout,
        stderr,
        exit_code,
        elapsed_ms,
        timed_out,
        cancelled,
        truncated,
        full_output_path,
    })
}

fn kill_process_group(pid: i32, child: &mut std::process::Child) {
    #[cfg(unix)]
    unsafe {
        libc::killpg(pid, libc::SIGKILL);
    }
    let _ = child.kill();
}

fn truncate_middle(s: &str, max_chars: usize) -> (String, bool) {
    if max_chars == 0 || s.chars().count() <= max_chars {
        return (s.to_string(), false);
    }
    let half = max_chars / 2;
    let head: String = s.chars().take(half).collect();
    let total_chars = s.chars().count();
    let tail: String = s.chars().skip(total_chars.saturating_sub(half)).collect();
    let omitted = total_chars.saturating_sub(half * 2);
    (
        format!("{head}\n...[{omitted} chars omitted]...\n{tail}"),
        true,
    )
}
