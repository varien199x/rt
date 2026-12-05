#!/usr/bin/env python3
"""
Minimal self-contained distribution packager and footprint auditor for `rt`.

Produces two distribution profiles:
  - `lite` (default):
      Packages the POSIX sh preflight launcher (`rt`, plus `qwen4-rt` symlink),
      stripped Rust executable (`bin/rt-bin`), stripped persistent inference worker
      (`bin/llama-ref-worker`), and the 6 required `llama.cpp`/`ggml` shared libraries
      (including `libllama-common.so.1` for model-agnostic chat templates & tool parsing).
      Compatible CUDA runtime libraries (`libcudart.so.13`, `libcublas.so.13`,
      `libcublasLt.so.13`) are resolved from the host environment.
  - `standalone`:
      Packages everything in `lite` PLUS the 3 required NVIDIA CUDA runtime shared
      libraries (`libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13`) inside
      `lib/` with `$ORIGIN/../lib` / `$ORIGIN` RUNPATH precedence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Dict, List


REPO_DIR = Path(__file__).resolve().parent.parent
HOME_DIR = Path.home()
LLAMA_SRC = Path(os.environ.get("LLAMA_SRC", str(HOME_DIR / "src/llama.cpp")))
LLAMA_BUILD_BIN = Path(os.environ.get("LLAMA_BUILD_BIN", str(HOME_DIR / "build/llama.cpp-cuda/bin")))
CUDA_LIB_DIR = Path(os.environ.get("CUDA_LIB_DIR", "/usr/local/cuda/targets/x86_64-linux/lib"))
CARGO_TARGET_DIR = Path(os.environ.get("CARGO_TARGET_DIR", str(HOME_DIR / ".cache/qwen4-rt-target")))
RUST_BIN = CARGO_TARGET_DIR / "release/rt-bin"

APP_BUDGET_BYTES = 10_000_000  # Strict < 10 MB combined stripped application executables cap

LLAMA_SONAMES = [
    "libllama.so.1",
    "libllama-common.so.1",
    "libggml.so.1",
    "libggml-base.so.1",
    "libggml-cpu.so.1",
    "libggml-cuda.so.1",
]

CUDA_SONAMES = [
    "libcudart.so.13",
    "libcublas.so.13",
    "libcublasLt.so.13",
]

LAUNCHER_SH = """#!/bin/sh
# Dependency-free POSIX launcher & preflight check for `rt`.
# Verifies required shared libraries BEFORE execing `bin/rt-bin` so missing
# NVIDIA driver or CUDA runtime libraries produce an actionable diagnostic.
set -eu

# Resolve script directory (handles symlinks such as `qwen4-rt -> rt`)
SELF="$0"
while [ -L "$SELF" ]; do
    DIR=$(CDPATH= cd -- "$(dirname -- "$SELF")" && pwd)
    LINK=$(readlink "$SELF")
    case "$LINK" in
        /*) SELF="$LINK" ;;
        *) SELF="$DIR/$LINK" ;;
    esac
done
ROOT=$(CDPATH= cd -- "$(dirname -- "$SELF")" && pwd)
BIN="$ROOT/bin/rt-bin"
WORKER="$ROOT/bin/llama-ref-worker"

if [ ! -x "$BIN" ]; then
    echo "rt: missing executable $BIN" >&2
    exit 127
fi

# Skip preflight check only if explicitly opted out (e.g. RT_SKIP_PREFLIGHT=1)
if [ "${RT_SKIP_PREFLIGHT:-0}" != "1" ] && command -v ldd >/dev/null 2>&1; then
    MISSING=""
    for TARGET in "$BIN" "$WORKER"; do
        [ -x "$TARGET" ] || continue
        OUT=$(ldd "$TARGET" 2>&1 || true)
        FOUND=$(printf '%s\\n' "$OUT" | awk '/=> not found/ {print $1}')
        if [ -n "$FOUND" ]; then
            for LIB in $FOUND; do
                case " $MISSING " in
                    *" $LIB "*) ;;
                    *) MISSING="$MISSING $LIB" ;;
                esac
            done
        fi
    done
    if [ -n "$MISSING" ]; then
        echo "rt: preflight check failed — missing required shared libraries:" >&2
        for LIB in $MISSING; do
            case "$LIB" in
                libcudart.so.*|libcublas.so.*|libcublasLt.so.*)
                    echo "  - $LIB (install a compatible host CUDA 13.x runtime or use the standalone distribution)" >&2
                    ;;
                libcuda.so.*)
                    echo "  - $LIB (install or expose the host NVIDIA GPU driver)" >&2
                    ;;
                *)
                    echo "  - $LIB (verify your rt distribution lib/ directory is intact)" >&2
                    ;;
            esac
        done
        echo "Run 'rt doctor' after resolving library paths (or use the standalone archive)." >&2
        exit 127
    fi
fi

export RT_LLAMA_REF_WORKER="$WORKER"
exec "$BIN" "$@"
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def patch_elf_rpath_inplace(path: Path, old_prefix: bytes, new_rpath: bytes) -> bool:
    """Safely shortens an existing NUL-terminated RUNPATH/RPATH string in-place inside .dynstr."""
    data = bytearray(path.read_bytes())
    target = old_prefix + b"\x00"
    idx = data.find(target)
    if idx < 0:
        return False
    if len(new_rpath) > len(old_prefix):
        raise ValueError(f"new rpath {new_rpath!r} longer than existing {old_prefix!r}")
    replacement = new_rpath + b"\x00" * (len(target) - len(new_rpath))
    data[idx : idx + len(target)] = replacement
    path.write_bytes(data)
    return True


def strip_binary(path: Path, strip_all: bool = False) -> tuple[int, int]:
    before = path.stat().st_size
    cmd = ["strip", "--strip-all" if strip_all else "--strip-unneeded", str(path)]
    subprocess.run(cmd, check=True)
    after = path.stat().st_size
    return before, after


def read_runpath(path: Path) -> List[str]:
    out = subprocess.check_output(["readelf", "-d", str(path)], text=True)
    res = []
    for line in out.splitlines():
        if "RUNPATH" in line or "RPATH" in line:
            res.append(line.strip())
    return res


def check_ldd(path: Path, dist_lib: Path, profile: str) -> List[Dict[str, object]]:
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    out = subprocess.check_output(["ldd", str(path)], env=env, text=True)
    resolved: List[Dict[str, object]] = []
    for line in out.splitlines():
        line = line.strip()
        if "=>" in line:
            name, rest = [p.strip() for p in line.split("=>", 1)]
            target = rest.split("(", 1)[0].strip()
            resolved_target = str(Path(target).resolve()) if target and target != "not found" else target
            in_dist = resolved_target.startswith(str(dist_lib.resolve()))
            resolved.append({"soname": name, "path": resolved_target, "bundled": in_dist})
            if target == "not found":
                raise RuntimeError(f"Unresolved shared library in {path}: {name}")
            if name.startswith("libllama") or name.startswith("libggml"):
                if not in_dist:
                    raise RuntimeError(
                        f"Expected {name} in {path} to resolve inside {dist_lib}, got {target}"
                    )
            elif name.startswith("libcudart") or name.startswith("libcublas"):
                if profile == "standalone" and not in_dist:
                    raise RuntimeError(
                        f"[standalone] Expected {name} in {path} to resolve inside {dist_lib}, got {target}"
                    )
                if profile == "lite" and in_dist:
                    raise RuntimeError(
                        f"[lite] Expected {name} in {path} to resolve from host, but resolved inside {dist_lib}"
                    )
    return resolved


def build_profile(profile: str, dist_dir: Path, out_json: Path, skip_build: bool, keep_tarball: Path | None = None) -> dict:
    dist_dir = dist_dir.resolve()
    bin_dir = dist_dir / "bin"
    lib_dir = dist_dir / "lib"
    if dist_dir.exists():
        shutil.rmtree(dist_dir)
    bin_dir.mkdir(parents=True, exist_ok=True)
    lib_dir.mkdir(parents=True, exist_ok=True)

    exe_rpath = "$ORIGIN/../lib" if profile == "standalone" else "$ORIGIN/../lib:/usr/local/cuda/lib64"
    so_rpath = b"$ORIGIN" if profile == "standalone" else b"$ORIGIN:/usr/local/cuda/lib64"

    # 1. Build release rt-bin (preserving experimental native-cuda support)
    if not skip_build:
        env = os.environ.copy()
        env["PATH"] = f"{os.path.expanduser('~')}/.cargo/bin:/usr/local/cuda/bin:{env.get('PATH', '')}"
        env["CARGO_TARGET_DIR"] = str(CARGO_TARGET_DIR)
        subprocess.run(
            [
                "cargo",
                "rustc",
                "--release",
                "-p",
                "qwen4-cli",
                "--bin",
                "rt-bin",
                "--features",
                "cuda",
                "--",
                "-C",
                f"link-arg=-Wl,-rpath,{exe_rpath}",
            ],
            cwd=REPO_DIR,
            env=env,
            check=True,
        )

    # 2. Copy & strip bin/rt-bin
    dst_rt = bin_dir / "rt-bin"
    shutil.copy2(RUST_BIN, dst_rt)
    os.chmod(dst_rt, 0o755)
    rt_before, rt_after = strip_binary(dst_rt, strip_all=True)

    # 3. Compile bin/llama-ref-worker against libllama-common + libllama + ggml & strip
    host_cxx = "/usr/bin/g++-14" if Path("/usr/bin/g++-14").is_file() else "g++"
    dst_worker = bin_dir / "llama-ref-worker"
    subprocess.run(
        [
            host_cxx,
            "-O3",
            "-std=c++17",
            f"-I{LLAMA_SRC / 'include'}",
            f"-I{LLAMA_SRC / 'common'}",
            f"-I{LLAMA_SRC / 'ggml/include'}",
            f"-I{LLAMA_SRC / 'vendor'}",
            str(REPO_DIR / "tools/llama_ref_worker.cpp"),
            f"-L{LLAMA_BUILD_BIN}",
            f"-Wl,-rpath,{exe_rpath}",
            "-lllama-common",
            "-lllama",
            "-lggml",
            "-lggml-base",
            "-lggml-cpu",
            "-lggml-cuda",
            "-L/usr/local/cuda/lib64",
            "-lcudart",
            "-lcublas",
            "-lpthread",
            "-ldl",
            "-o",
            str(dst_worker),
        ],
        check=True,
    )
    os.chmod(dst_worker, 0o755)
    worker_before, worker_after = strip_binary(dst_worker, strip_all=True)

    # 4. Write POSIX sh launcher `rt` (LF-clean!) and `qwen4-rt -> rt` compatibility symlink
    launcher_path = dist_dir / "rt"
    launcher_path.write_bytes(LAUNCHER_SH.encode("utf-8"))
    os.chmod(launcher_path, 0o755)
    launcher_bytes = launcher_path.stat().st_size

    compat_link = dist_dir / "qwen4-rt"
    if compat_link.exists() or compat_link.is_symlink():
        compat_link.unlink()
    os.symlink("rt", compat_link)

    # 4b. Copy license and third-party notices into distribution root
    notice_files = []
    for doc_name in ("LICENSE", "THIRD_PARTY_NOTICES"):
        src_doc = REPO_DIR / doc_name
        if src_doc.is_file():
            dst_doc = dist_dir / doc_name
            shutil.copy2(src_doc, dst_doc)
            notice_files.append({"file": doc_name, "bytes": dst_doc.stat().st_size, "sha256": sha256_file(dst_doc)})

    # 5. Enforce strict < 10 MB combined stripped application executable budget
    app_bytes = rt_after + worker_after
    if app_bytes >= APP_BUDGET_BYTES:
        raise RuntimeError(
            f"Combined stripped application executables ({app_bytes:,} B) exceeded 10,000,000 B budget!"
        )

    # 6. Package required llama.cpp / ggml shared libraries, patch RUNPATH, strip
    llama_files = []
    for soname in LLAMA_SONAMES:
        src = (LLAMA_BUILD_BIN / soname).resolve()
        dst = lib_dir / soname
        shutil.copy2(src, dst)
        os.chmod(dst, 0o755)
        old_bin = str(LLAMA_BUILD_BIN).encode("utf-8")
        patch_elf_rpath_inplace(dst, old_bin + b":", so_rpath)
        patch_elf_rpath_inplace(dst, old_bin, so_rpath)
        b_sz, a_sz = strip_binary(dst, strip_all=False)
        llama_files.append(
            {
                "file": f"lib/{soname}",
                "source": str(src),
                "bytes_before_strip": b_sz,
                "bytes_after_strip": a_sz,
                "mib_after_strip": round(a_sz / (1024 * 1024), 3),
                "sha256": sha256_file(dst),
                "runpath": read_runpath(dst),
            }
        )

    # 7. Profile-specific CUDA runtime library handling
    cuda_files = []
    if profile == "standalone":
        for soname in CUDA_SONAMES:
            src = (CUDA_LIB_DIR / soname).resolve()
            dst = lib_dir / soname
            shutil.copy2(src, dst)
            os.chmod(dst, 0o755)
            sz = dst.stat().st_size
            cuda_files.append(
                {
                    "file": f"lib/{soname}",
                    "source": str(src),
                    "bytes_before_strip": sz,
                    "bytes_after_strip": sz,
                    "mib_after_strip": round(sz / (1024 * 1024), 3),
                    "sha256": sha256_file(dst),
                    "note": "NVIDIA prebuilt CUDA runtime shared library (unmodified to preserve GPU fatbins)",
                }
            )

    # 8. Verify ldd resolution for the selected profile
    ldd_rt = check_ldd(dst_rt, lib_dir, profile)
    ldd_worker = check_ldd(dst_worker, lib_dir, profile)

    # 9. Compute exact totals + gzip archive footprint
    tar_path = keep_tarball or Path(f"/tmp/rt-v0.1.0-linux-x86_64-cuda-{profile}.tar.gz")
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:gz", compresslevel=6) as tf:
        tf.add(dist_dir, arcname=f"rt-v0.1.0-linux-x86_64-cuda-{profile}")
    tar_gz_bytes = tar_path.stat().st_size
    tar_gz_sha256 = sha256_file(tar_path)
    if keep_tarball is None:
        tar_path.unlink()

    llama_before = sum(x["bytes_before_strip"] for x in llama_files)
    llama_after = sum(x["bytes_after_strip"] for x in llama_files)
    cuda_total = sum(x["bytes_after_strip"] for x in cuda_files)
    total_before = launcher_bytes + rt_before + worker_before + llama_before + cuda_total
    total_after = launcher_bytes + app_bytes + llama_after + cuda_total

    report = {
        "profile": profile,
        "dist_dir": str(dist_dir),
        "file_count": 3 + len(notice_files) + len(llama_files) + len(cuda_files),
        "notices": notice_files,
        "cuda_resolution": "bundled ($ORIGIN/../lib)" if profile == "standalone" else "host environment (/usr/local/cuda/lib64 + ld.so.cache)",
        "launcher": {
            "file": "rt",
            "bytes": launcher_bytes,
            "sha256": sha256_file(launcher_path),
            "compat_symlink": "qwen4-rt -> rt",
        },
        "executables": [
            {
                "file": "bin/rt-bin",
                "bytes_before_strip": rt_before,
                "bytes_after_strip": rt_after,
                "mib_after_strip": round(rt_after / (1024 * 1024), 3),
                "sha256": sha256_file(dst_rt),
                "runpath": read_runpath(dst_rt),
            },
            {
                "file": "bin/llama-ref-worker",
                "bytes_before_strip": worker_before,
                "bytes_after_strip": worker_after,
                "mib_after_strip": round(worker_after / (1024 * 1024), 3),
                "sha256": sha256_file(dst_worker),
                "runpath": read_runpath(dst_worker),
            },
        ],
        "llama_runtime_libs": llama_files,
        "cuda_runtime_libs": cuda_files,
        "totals": {
            "application_launcher_bytes": launcher_bytes,
            "application_rt_bin_bytes": rt_after,
            "application_rt_bin_mib": round(rt_after / (1024 * 1024), 3),
            "application_worker_bytes": worker_after,
            "application_worker_mib": round(worker_after / (1024 * 1024), 3),
            "application_total_bytes": app_bytes,
            "application_total_mib": round(app_bytes / (1024 * 1024), 3),
            "application_incl_launcher_bytes": app_bytes + launcher_bytes,
            "under_10mb_cap": app_bytes < APP_BUDGET_BYTES,
            "llama_ggml_libs_bytes": llama_after,
            "llama_ggml_libs_mib": round(llama_after / (1024 * 1024), 3),
            "cuda_runtime_libs_bytes": cuda_total,
            "cuda_runtime_libs_mib": round(cuda_total / (1024 * 1024), 3),
            "distribution_unstripped_bytes": total_before,
            "distribution_unstripped_mib": round(total_before / (1024 * 1024), 2),
            "distribution_stripped_bytes": total_after,
            "distribution_stripped_mib": round(total_after / (1024 * 1024), 2),
            "tar_gz_bytes": tar_gz_bytes,
            "tar_gz_mib": round(tar_gz_bytes / (1024 * 1024), 2),
            "tar_gz_sha256": tar_gz_sha256,
        },
        "ldd_verification": {
            "rt_bin": ldd_rt,
            "llama_ref_worker": ldd_worker,
        },
        "excluded_artifacts": [
            "llama-server (not built/packaged)",
            "llama-cli / llama-completion / llama-bench (not packaged)",
            "libcurl / HTTP libraries (not linked)",
            "libcuda.so.1 (host NVIDIA driver stub; never bundled)",
            "GGUF model weights (stored separately)",
        ] + (["libcudart/libcublas/libcublasLt (resolved from host CUDA runtime)"] if profile == "lite" else []),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[{profile}] totals: {json.dumps(report['totals'], indent=2)}")
    print(f"[{profile}] wrote {out_json}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--profile",
        choices=["lite", "standalone", "both"],
        default="lite",
        help="Distribution profile: lite (default, host CUDA) | standalone (bundled CUDA) | both",
    )
    ap.add_argument("--dist-dir", type=Path, default=None, help="Output directory (or base dir when --profile both)")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--tarball-dir", type=Path, default=None, help="Optional directory to keep release .tar.gz archives")
    ap.add_argument("--skip-build", action="store_true")
    args = ap.parse_args()

    if args.profile == "both":
        base_dir = args.dist_dir or (REPO_DIR / "dist")
        out_dir = args.out_json.parent if args.out_json else (REPO_DIR / "results/v0.1.0")
        t_lite = (args.tarball_dir / "rt-v0.1.0-linux-x86_64-cuda-lite.tar.gz") if args.tarball_dir else None
        t_std = (args.tarball_dir / "rt-v0.1.0-linux-x86_64-cuda-standalone.tar.gz") if args.tarball_dir else None
        r_lite = build_profile("lite", base_dir / "rt-lite", out_dir / "footprint_lite.json", args.skip_build, t_lite)
        r_std = build_profile("standalone", base_dir / "rt-standalone", out_dir / "footprint_standalone.json", False, t_std)
        summary = {
            "lite": r_lite["totals"],
            "standalone": r_std["totals"],
        }
        (out_dir / "footprint_comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    else:
        dist_dir = args.dist_dir or (REPO_DIR / f"dist-{args.profile}")
        out_json = args.out_json or (REPO_DIR / f"results/v0.1.0/footprint_{args.profile}.json")
        tarball = (args.tarball_dir / f"rt-v0.1.0-linux-x86_64-cuda-{args.profile}.tar.gz") if args.tarball_dir else None
        build_profile(args.profile, dist_dir, out_json, args.skip_build, tarball)


if __name__ == "__main__":
    main()
