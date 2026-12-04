use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=cuda/qwen4_kernels.cu");

    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }

    let cuda_root = env::var("CUDA_HOME")
        .or_else(|_| env::var("CUDA_PATH"))
        .unwrap_or_else(|_| "/usr/local/cuda".to_string());
    let nvcc = PathBuf::from(&cuda_root).join("bin/nvcc");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let obj_path = out_dir.join("qwen4_kernels.o");
    let lib_path = out_dir.join("libqwen4_cuda.a");

    let arch = env::var("QWEN4_CUDA_ARCH").unwrap_or_else(|_| "sm_120".to_string());
    let host_cc = env::var("QWEN4_CUDA_HOST_CC").unwrap_or_else(|_| {
        if PathBuf::from("/usr/bin/g++-14").is_file() {
            "/usr/bin/g++-14".to_string()
        } else {
            "g++".to_string()
        }
    });

    let status = Command::new(&nvcc)
        .args([
            "-O3",
            "--use_fast_math",
            "-std=c++17",
            &format!("-arch={arch}"),
            "-ccbin",
            &host_cc,
            "-Xcompiler",
            "-fPIC",
            "-c",
            "cuda/qwen4_kernels.cu",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .expect("failed to invoke nvcc to compile qwen4_kernels.cu");
    assert!(status.success(), "nvcc compilation of qwen4_kernels.cu failed");

    let ar_status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to run ar");
    assert!(ar_status.success(), "ar failed to archive libqwen4_cuda.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native={cuda_root}/lib64");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{cuda_root}/lib64");
    println!("cargo:rustc-link-lib=static=qwen4_cuda");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
