#!/usr/bin/env python3
"""
Minimal self-contained distribution packager and footprint auditor for `qwen4-rt`.

Supports two distribution profiles:
  - `lite` (default):
      Packages the stripped Rust executable (`qwen4-rt`), persistent inference worker
      (`llama-ref-worker`), and the 5 required `llama.cpp`/`ggml` shared libraries.
      Compatible CUDA runtime libraries (`libcudart.so.13`, `libcublas.so.13`,
      `libcublasLt.so.13`) are resolved from the host environment.
  - `standalone`:
      Packages everything in `lite` PLUS the 3 required NVIDIA CUDA runtime shared
      libraries (`libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13`) inside
      `lib/` with `$ORIGIN/lib` / `$ORIGIN` RUNPATH precedence.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Dict, List


REPO_DIR = Path("/mnt/c/Users/npitt/.gemini/antigravity/scratch/qwen4-freehand")
LLAMA_SRC = Path("/home/b4ph/src/llama.cpp")
LLAMA_BUILD_BIN = Path("/home/b4ph/build/llama.cpp-cuda/bin")
CUDA_LIB_DIR = Path("/usr/local/cuda/targets/x86_64-linux/lib")
RUST_BIN = Path("/home/b4ph/.cache/qwen4-rt-target/release/qwen4-rt")

LLAMA_SONAMES = [
    "libllama.so.1",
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
            in_dist = target.startswith(str(dist_lib))
            resolved.append({"soname": name, "path": target, "bundled": in_dist})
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


def build_profile(profile: str, dist_dir: Path, out_json: Path, skip_build: bool) -> dict:
    dist_dir = dist_dir.resolve()
    lib_dir = dist_dir / "lib"
    if dist_dir.exists():
        shutil.rmtree(dist_dir)
    lib_dir.mkdir(parents=True, exist_ok=True)

    # RUNPATH order: always prefer `$ORIGIN/lib` (`$ORIGIN` for libs) first so `standalone`
    # binds bundled CUDA libs, while `lite` falls through to `/usr/local/cuda/lib64` & ld.so.cache.
    exe_rpath = "$ORIGIN/lib" if profile == "standalone" else "$ORIGIN/lib:/usr/local/cuda/lib64"
    so_rpath = b"$ORIGIN" if profile == "standalone" else b"$ORIGIN:/usr/local/cuda/lib64"

    # 1. Build release qwen4-rt (preserving experimental native-cuda support)
    if not skip_build:
        env = os.environ.copy()
        env["PATH"] = f"{os.path.expanduser('~')}/.cargo/bin:/usr/local/cuda/bin:{env.get('PATH', '')}"
        env["CARGO_TARGET_DIR"] = "/home/b4ph/.cache/qwen4-rt-target"
        subprocess.run(
            [
                "cargo",
                "rustc",
                "--release",
                "-p",
                "qwen4-cli",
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

    # 2. Copy & strip qwen4-rt
    dst_rt = dist_dir / "qwen4-rt"
    shutil.copy2(RUST_BIN, dst_rt)
    os.chmod(dst_rt, 0o755)
    rt_before, rt_after = strip_binary(dst_rt, strip_all=True)

    # 3. Compile llama-ref-worker directly with profile RUNPATH & strip
    host_cxx = "/usr/bin/g++-14" if Path("/usr/bin/g++-14").is_file() else "g++"
    dst_worker = dist_dir / "llama-ref-worker"
    subprocess.run(
        [
            host_cxx,
            "-O3",
            "-std=c++17",
            f"-I{LLAMA_SRC / 'include'}",
            f"-I{LLAMA_SRC / 'ggml/include'}",
            f"-I{LLAMA_SRC / 'vendor'}",
            str(REPO_DIR / "tools/llama_ref_worker.cpp"),
            f"-L{LLAMA_BUILD_BIN}",
            f"-Wl,-rpath,{exe_rpath}",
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

    # 4. Package required llama.cpp / ggml shared libraries, patch RUNPATH, strip
    llama_files = []
    for soname in LLAMA_SONAMES:
        src = (LLAMA_BUILD_BIN / soname).resolve()
        dst = lib_dir / soname
        shutil.copy2(src, dst)
        os.chmod(dst, 0o755)
        patch_elf_rpath_inplace(dst, b"/home/b4ph/build/llama.cpp-cuda/bin:", so_rpath)
        patch_elf_rpath_inplace(dst, b"/home/b4ph/build/llama.cpp-cuda/bin", so_rpath)
        b_sz, a_sz = strip_binary(dst, strip_all=False)
        llama_files.append(
            {
                "file": f"lib/{soname}",
                "source": str(src),
                "bytes_before_strip": b_sz,
                "bytes_after_strip": a_sz,
                "mib_after_strip": round(a_sz / (1024 * 1024), 3),
                "runpath": read_runpath(dst),
            }
        )

    # 5. Profile-specific CUDA runtime library handling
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
                    "note": "NVIDIA prebuilt CUDA runtime shared library (unmodified to preserve GPU fatbins)",
                }
            )

    # 6. Verify ldd resolution for the selected profile
    ldd_rt = check_ldd(dst_rt, lib_dir, profile)
    ldd_worker = check_ldd(dst_worker, lib_dir, profile)

    # 7. Compute exact totals + gzip archive footprint (deleted after measurement)
    tar_path = Path(f"/tmp/qwen4-rt-dist-{profile}.tar.gz")
    with tarfile.open(tar_path, "w:gz", compresslevel=6) as tf:
        tf.add(dist_dir, arcname=f"qwen4-rt-{profile}")
    tar_gz_bytes = tar_path.stat().st_size
    tar_path.unlink()

    llama_before = sum(x["bytes_before_strip"] for x in llama_files)
    llama_after = sum(x["bytes_after_strip"] for x in llama_files)
    cuda_total = sum(x["bytes_after_strip"] for x in cuda_files)
    app_bytes = rt_after + worker_after
    total_before = rt_before + worker_before + llama_before + cuda_total
    total_after = app_bytes + llama_after + cuda_total

    report = {
        "profile": profile,
        "dist_dir": str(dist_dir),
        "file_count": 2 + len(llama_files) + len(cuda_files),
        "cuda_resolution": "bundled ($ORIGIN/lib)" if profile == "standalone" else "host environment (/usr/local/cuda/lib64 + ld.so.cache)",
        "executables": [
            {
                "file": "qwen4-rt",
                "bytes_before_strip": rt_before,
                "bytes_after_strip": rt_after,
                "mib_after_strip": round(rt_after / (1024 * 1024), 3),
                "runpath": read_runpath(dst_rt),
            },
            {
                "file": "llama-ref-worker",
                "bytes_before_strip": worker_before,
                "bytes_after_strip": worker_after,
                "mib_after_strip": round(worker_after / (1024 * 1024), 3),
                "runpath": read_runpath(dst_worker),
            },
        ],
        "llama_runtime_libs": llama_files,
        "cuda_runtime_libs": cuda_files,
        "totals": {
            "application_qwen4_rt_bytes": rt_after,
            "application_qwen4_rt_mib": round(rt_after / (1024 * 1024), 3),
            "application_worker_bytes": worker_after,
            "application_worker_mib": round(worker_after / (1024 * 1024), 3),
            "application_total_bytes": app_bytes,
            "application_total_mib": round(app_bytes / (1024 * 1024), 3),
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
        },
        "ldd_verification": {
            "qwen4_rt": ldd_rt,
            "llama_ref_worker": ldd_worker,
        },
        "excluded_artifacts": [
            "llama-server (not built/packaged)",
            "llama-cli / llama-completion / llama-bench (not packaged)",
            "libcurl / HTTP libraries (not linked)",
            "libcuda.so.1 (host NVIDIA driver stub; never bundled)",
            "GGUF model weights (32.90 GB, stored separately)",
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
    ap.add_argument("--skip-build", action="store_true")
    args = ap.parse_args()

    if args.profile == "both":
        base_dir = args.dist_dir or (REPO_DIR / "dist")
        out_dir = (args.out_json.parent if args.out_json else (REPO_DIR / "results/dist_profiles"))
        r_lite = build_profile("lite", base_dir / "qwen4-rt-lite", out_dir / "footprint_lite.json", args.skip_build)
        r_std = build_profile("standalone", base_dir / "qwen4-rt-standalone", out_dir / "footprint_standalone.json", False)
        summary = {
            "lite": r_lite["totals"],
            "standalone": r_std["totals"],
        }
        (out_dir / "footprint_comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    else:
        dist_dir = args.dist_dir or (REPO_DIR / f"dist-{args.profile}")
        out_json = args.out_json or (REPO_DIR / f"results/dist_profiles/footprint_{args.profile}.json")
        build_profile(args.profile, dist_dir, out_json, args.skip_build)


if __name__ == "__main__":
    main()
