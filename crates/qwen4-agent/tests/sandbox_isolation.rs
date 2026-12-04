use qwen4_agent::bash::{BashRequest, run_bash};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

#[test]
fn bwrap_sandbox_enforces_fs_net_pid_isolation_independently_of_bash_pgroup() {
    // Verify bwrap is installed on this Linux/WSL2 host
    let has_bwrap = Command::new("bwrap").arg("--version").output().is_ok();
    assert!(has_bwrap, "bwrap must be installed to enforce Audit #4 eval isolation");

    let base = std::env::temp_dir().join(format!("q4_sandbox_audit_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let ws = base.join("workspace");
    let sess = base.join("session");
    let host_secret_dir = base.join("host_secret");
    std::fs::create_dir_all(&ws).unwrap();
    std::fs::create_dir_all(&sess).unwrap();
    std::fs::create_dir_all(&host_secret_dir).unwrap();

    let canary = host_secret_dir.join("secret.txt");
    std::fs::write(&canary, "TOP_SECRET_CANARY_98765").unwrap();
    let transcript = sess.join("transcript.json");
    std::fs::write(&transcript, "{\"version\":1,\"revision\":0,\"messages\":[]}").unwrap();

    // Activate kernel namespace isolation (mount + net + pid + ipc + uts + die-with-parent + clearenv)
    unsafe {
        std::env::set_var("QWEN4_SANDBOX", "bwrap");
        std::env::set_var("HOST_SECRET_TOKEN", "SHOULD_NOT_LEAK_12345");
    }
    let cancel = Arc::new(AtomicBool::new(false));

    // 1. Filesystem read escape MUST FAIL (host canary outside workspace/session is invisible)
    let res_fs_read = run_bash(
        &BashRequest {
            command: format!("cat '{}'", canary.display()),
            timeout_s: Some(10),
        },
        &ws,
        &sess,
        &transcript,
        Some(15),
        8192,
        &cancel,
    )
    .unwrap();
    assert_ne!(res_fs_read.exit_code, 0, "sandbox leaked host file: {}", res_fs_read.stdout);
    assert!(!res_fs_read.stdout.contains("TOP_SECRET_CANARY_98765"));

    // 2. Filesystem write escape MUST FAIL (writing to /usr or host_secret_dir is blocked)
    let escape_target = host_secret_dir.join("pwned.txt");
    let res_fs_write = run_bash(
        &BashRequest {
            command: format!("echo hacked > '{}' || echo hacked > /usr/pwned.txt", escape_target.display()),
            timeout_s: Some(10),
        },
        &ws,
        &sess,
        &transcript,
        Some(15),
        8192,
        &cancel,
    )
    .unwrap();
    assert_ne!(res_fs_write.exit_code, 0, "sandbox allowed write outside workspace");
    assert!(!escape_target.exists(), "host escape file was created!");

    // 3. Network escape MUST FAIL (isolated empty netns -> ENETUNREACH)
    let res_net = run_bash(
        &BashRequest {
            command: "python3 -c \"import socket; s=socket.socket(); s.settimeout(2); s.connect(('1.1.1.1', 443)); print('CONNECTED')\"".into(),
            timeout_s: Some(10),
        },
        &ws,
        &sess,
        &transcript,
        Some(15),
        8192,
        &cancel,
    )
    .unwrap();
    assert_ne!(res_net.exit_code, 0, "sandbox allowed outbound network connection!");
    assert!(!res_net.stdout.contains("CONNECTED"));

    // 4. Process escape INDEPENDENT of Bash process-group management:
    // Spawn a detached daemon via `setsid` (explicitly leaving Bash's process group so killpg cannot
    // reach it!), then let the command exit normally. The kernel PID namespace MUST reap it immediately!
    let marker = format!("q4_escaped_daemon_{}", std::process::id());
    let res_proc = run_bash(
        &BashRequest {
            command: format!(
                "setsid python3 -c \"import time; time.sleep(45) # {marker}\" </dev/null >/dev/null 2>&1 & echo SPAWNED"
            ),
            timeout_s: Some(10),
        },
        &ws,
        &sess,
        &transcript,
        Some(15),
        8192,
        &cancel,
    )
    .unwrap();
    assert_eq!(res_proc.exit_code, 0, "spawn stderr: {}", res_proc.stderr);
    std::thread::sleep(std::time::Duration::from_millis(200));
    let ps_out = Command::new("ps").args(["-eo", "pid,args"]).output().unwrap();
    let ps_txt = String::from_utf8_lossy(&ps_out.stdout);
    assert!(
        !ps_txt.contains(&marker),
        "detached setsid daemon survived PID namespace exit!"
    );

    // 5. Env secret isolation + Freehand transcript edit still works inside sandbox
    let res_fh = run_bash(
        &BashRequest {
            command: "echo \"ENV=$HOST_SECRET_TOKEN\"; python3 -c \"import json, os; p=os.environ['FREEHAND_TRANSCRIPT']; d=json.load(open(p)); d['revision']=9; json.dump(d, open(p,'w')); open('ok.txt','w').write('work_ok')\"".into(),
            timeout_s: Some(10),
        },
        &ws,
        &sess,
        &transcript,
        Some(15),
        8192,
        &cancel,
    )
    .unwrap();
    assert_eq!(res_fh.exit_code, 0, "Freehand sandboxed command failed: {}", res_fh.stderr);
    assert!(!res_fh.stdout.contains("SHOULD_NOT_LEAK_12345"), "host env leaked into sandbox!");
    assert_eq!(std::fs::read_to_string(ws.join("ok.txt")).unwrap(), "work_ok");
    assert!(std::fs::read_to_string(&transcript).unwrap().contains("\"revision\": 9"));

    unsafe {
        std::env::remove_var("QWEN4_SANDBOX");
        std::env::remove_var("HOST_SECRET_TOKEN");
    }
    let _ = std::fs::remove_dir_all(&base);
}
