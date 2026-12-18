use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=native/nova_cuda.cu");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=NOVA_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=NOVA_NVCC_FLAGS");
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let target = env::var("TARGET").expect("Cargo provides TARGET");
    assert_eq!(
        target, "x86_64-pc-windows-msvc",
        "the Nova CUDA backend currently builds only for x64 Windows with MSVC"
    );
    let sdk = PathBuf::from(
        env::var_os("CUDA_PATH").expect("set CUDA_PATH to the installed CUDA Toolkit directory"),
    );
    let nvcc = sdk.join("bin").join("nvcc.exe");
    let sdk_lib = sdk.join("lib").join("x64");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo provides OUT_DIR"));
    let object = out.join("nova_cuda.obj");
    let library = out.join("nova_cuda.lib");

    // NOVA_CUDA_ARCH: sm_80, sm_86, sm_89, sm_120, ... or compute_80 (PTX, JIT-compiled by the driver).
    // The kernels use int8 mma.sync (m16n8k32), so compute capability 8.0 (RTX 30 / A100) is the minimum.
    // tools\build-engine.ps1 picks it from nvidia-smi; the default is the tested RTX 40 (sm_89).
    let arch = env::var("NOVA_CUDA_ARCH").unwrap_or_else(|_| "sm_89".to_string());
    let extra: Vec<String> = env::var("NOVA_NVCC_FLAGS")
        .map(|flags| flags.split_whitespace().map(str::to_string).collect())
        .unwrap_or_default();
    run(Command::new(&nvcc)
        .args(["--compile", "--std=c++17", "-O3"])
        .arg(format!("--gpu-architecture={arch}"))
        .args(&extra)
        .args(["-Xcompiler=/MD", "-o"])
        .arg(&object)
        .arg("native/nova_cuda.cu"));
    run(Command::new(&nvcc)
        .args(["--lib", "-o"])
        .arg(&library)
        .arg(&object));

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-search=native={}", sdk_lib.display());
    println!("cargo:rustc-link-lib=static=nova_cuda");
    println!("cargo:rustc-link-lib=dylib=cudart");
}

fn run(command: &mut Command) {
    let status = command
        .status()
        .unwrap_or_else(|error| panic!("could not start CUDA Toolkit compiler: {error}"));
    assert!(status.success(), "CUDA Toolkit compiler returned {status} for {command:?}");
}
