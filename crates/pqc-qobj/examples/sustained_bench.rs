//! Community 10-second sustained throughput benchmark suite & auto-report generator for `pqc-qobj`.
//!
//! Runs sustained 10-second benchmarks across:
//! 1. **DDR5 / System RAM** — `QOBJ v1` (XChaCha20) vs. `QOBJ v2` (HW AES-256-GCM + EpochKek + Parallel SHA3-256 Tree + Zero-Copy) + 10 KiB Small-Object IOPS
//! 2. **Local NVMe Storage** — End-to-End Seal+Write & Read+Open (defaults to OS temp dir on C:/NVMe, auto-cleaned)
//! 3. **NVIDIA CUDA GPU** (optional, auto-detected via `nvcc` + `nvidia-smi`) — VRAM kernel throughput + PCIe H2D/Kernel/D2H pipeline
//!
//! Automatically writes/updates `benchmarks/BENCHMARK_REPORT.md` with full hardware/OS specs and
//! baseline comparisons (QA Docker Legacy 170x write-amp, Single-Threaded SHA3-256 v1 baseline,
//! and current Parallel QOBJ v2 + GPU run).
//!
//! Run with hardware AES-NI / AVX2 / ARMv8 Crypto CE enabled:
//!   RUSTFLAGS="-C target-cpu=native" cargo run --release --example sustained_bench -p pqc-qobj -- [nvme_dir] [seconds]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use pqc_kem::fips203::MlKem1024Keypair;
use pqc_qobj::{
    EpochKek, QobjConfig, open_bytes, open_bytes_with_epoch, seal_bytes, seal_bytes_with_epoch,
};
use rand::rngs::OsRng;

struct BenchResult {
    mib_s: f64,
    iters: usize,
    secs: f64,
}

struct SystemSpecs {
    os: String,
    cpu: String,
    cores: String,
    ram: String,
    nvme_model: String,
    gpu: String,
    rustc: String,
}

fn run_cmd(prog: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(prog).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() { None } else { Some(s) }
}

fn collect_system_specs() -> SystemSpecs {
    let rustc = run_cmd("rustc", &["--version"]).unwrap_or_else(|| "unknown".into());
    let gpu = run_cmd(
        "nvidia-smi",
        &[
            "--query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max",
            "--format=csv,noheader",
        ],
    )
    .map(|line| {
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() >= 5 {
            format!(
                "{} ({}, Driver {}, PCIe Gen{} x{})",
                parts[0], parts[1], parts[2], parts[3], parts[4]
            )
        } else {
            line
        }
    })
    .unwrap_or_else(|| "None detected (CPU-only run)".into());

    #[cfg(target_os = "windows")]
    let (os, cpu, cores, ram, nvme_model) = {
        let os = run_cmd(
            "powershell",
            &[
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_OperatingSystem | ForEach-Object { \"$($_.Caption) (Build $($_.BuildNumber))\" })",
            ],
        )
        .unwrap_or_else(|| format!("{} {}", std::env::consts::OS, std::env::consts::ARCH));
        let cpu = run_cmd(
            "powershell",
            &[
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
            ],
        )
        .unwrap_or_else(|| std::env::consts::ARCH.into());
        let cores = run_cmd(
            "powershell",
            &[
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor | Select-Object -First 1 | ForEach-Object { \"$($_.NumberOfCores) physical / $($_.NumberOfLogicalProcessors) logical\" })",
            ],
        )
        .unwrap_or_else(|| format!("{} logical", std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)));
        let ram = run_cmd(
            "powershell",
            &[
                "-NoProfile",
                "-Command",
                "\"{0:N1} GiB\" -f ((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)",
            ],
        )
        .unwrap_or_else(|| "unknown".into());
        let nvme_model = run_cmd(
            "powershell",
            &[
                "-NoProfile",
                "-Command",
                "(Get-PhysicalDisk | Where-Object { $_.BusType -eq 'NVMe' } | Select-Object -ExpandProperty FriendlyName) -join ', '",
            ],
        )
        .unwrap_or_else(|| "Local NVMe / OS Disk".into());
        (os, cpu, cores, ram, nvme_model)
    };

    #[cfg(not(target_os = "windows"))]
    let (os, cpu, cores, ram, nvme_model) = {
        let os = run_cmd("uname", &["-srm"])
            .unwrap_or_else(|| format!("{} {}", std::env::consts::OS, std::env::consts::ARCH));
        let cpu = run_cmd(
            "sh",
            &["-c", "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"],
        )
        .unwrap_or_else(|| std::env::consts::ARCH.into());
        let cores = format!(
            "{} logical",
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        );
        let ram = run_cmd("sh", &["-c", "free -h | awk '/Mem:/ {print $2}'"])
            .unwrap_or_else(|| "unknown".into());
        let nvme_model = "Local NVMe / OS Disk".into();
        (os, cpu, cores, ram, nvme_model)
    };

    SystemSpecs {
        os,
        cpu,
        cores,
        ram,
        nvme_model,
        gpu,
        rustc,
    }
}

fn bench_sustained(
    label: &str,
    duration: Duration,
    mut f: impl FnMut(usize) -> usize,
) -> BenchResult {
    let start = Instant::now();
    let mut iters = 0usize;
    let mut total_bytes = 0u64;
    while start.elapsed() < duration {
        let n = f(iters);
        total_bytes += n as u64;
        iters += 1;
    }
    let secs = start.elapsed().as_secs_f64();
    let mib_s = (total_bytes as f64 / (1024.0 * 1024.0)) / secs;
    println!(
        "  {label:<44}: {:>8.1} MiB/s  ({:.2} GiB/s) | {} iters in {:.2}s",
        mib_s,
        mib_s / 1024.0,
        iters,
        secs
    );
    BenchResult { mib_s, iters, secs }
}

fn run_gpu_benchmark(workspace_root: &Path, secs: u64) -> Option<HashMap<String, String>> {
    let cu_path = workspace_root.join("benchmarks").join("gpu_qobj_bench.cu");
    if !cu_path.exists() {
        return None;
    }
    let bin_name = if cfg!(target_os = "windows") {
        "gpu_qobj_bench.exe"
    } else {
        "gpu_qobj_bench"
    };
    let bin_path = std::env::temp_dir().join(bin_name);
    #[cfg(target_os = "windows")]
    let compile_ok = {
        let direct = Command::new("nvcc")
            .args(["-O3", "-o", bin_path.to_str()?, cu_path.to_str()?])
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if direct {
            true
        } else {
            let vcvars = run_cmd(
                "powershell",
                &[
                    "-NoProfile",
                    "-Command",
                    "$v = & \"${env:ProgramFiles(x86)}\\Microsoft Visual Studio\\Installer\\vswhere.exe\" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath; if ($v) { Join-Path $v 'VC\\Auxiliary\\Build\\vcvars64.bat' }",
                ],
            );
            if let Some(vc) = vcvars {
                let bat_path = std::env::temp_dir().join("pqc_qobj_nvcc.bat");
                let tmp_dir = std::env::temp_dir();
                let bat_content = format!(
                    "@echo off\r\ncall \"{}\" >nul\r\nset \"TEMP={}\"\r\nset \"TMP={}\"\r\nnvcc -O3 -arch=native -allow-unsupported-compiler -o \"{}\" \"{}\"\r\n",
                    vc,
                    tmp_dir.display(),
                    tmp_dir.display(),
                    bin_path.display(),
                    cu_path.display()
                );
                let _ = fs::write(&bat_path, bat_content);
                let ok = Command::new("cmd")
                    .args(["/c", bat_path.to_str()?])
                    .status()
                    .map(|s| s.success())
                    .unwrap_or(false);
                let _ = fs::remove_file(&bat_path);
                ok
            } else {
                false
            }
        }
    };
    #[cfg(not(target_os = "windows"))]
    let compile_ok = Command::new("nvcc")
        .args(["-O3", "-o", bin_path.to_str()?, cu_path.to_str()?])
        .status()
        .map(|s| s.success())
        .unwrap_or(false);

    if !compile_ok {
        return None;
    }
    let out = Command::new(&bin_path)
        .arg(secs.to_string())
        .output()
        .ok()?;
    let _ = fs::remove_file(&bin_path);
    if !out.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut map = HashMap::new();
    for line in stdout.lines() {
        if let Some((k, v)) = line.split_once('=') {
            map.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    if map.is_empty() { None } else { Some(map) }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let nvme_dir = if args.len() > 1 {
        PathBuf::from(&args[1])
    } else {
        std::env::temp_dir().join("pqc-qobj-nvme-bench")
    };
    let secs: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10);
    let dur = Duration::from_secs(secs);

    let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));

    fs::create_dir_all(&nvme_dir)?;
    let specs = collect_system_specs();

    let kp = MlKem1024Keypair::generate(&mut OsRng)?;
    let pk = kp.public_key();
    let epoch_id = [0x42; 32];
    let epoch_kek = EpochKek::encapsulate(&pk, epoch_id)?;

    let cfg_v1 = QobjConfig::data_lake(epoch_id);
    let cfg_v2 = QobjConfig::streaming_high_throughput(epoch_id);

    let payload_16m: Vec<u8> = (0usize..(16 * 1024 * 1024))
        .map(|i| ((i.wrapping_mul(31)) & 0xFF) as u8)
        .collect();

    let (_, sealed_v1) = seal_bytes(&pk, "bench/v1.sst", &payload_16m, &cfg_v1)?;
    let (_, sealed_v2) = seal_bytes_with_epoch(&epoch_kek, "bench/v2.sst", &payload_16m, &cfg_v2)?;

    println!("=========================================================================");
    println!("  pqc-qobj Community {secs}s Sustained Benchmark Suite (16 MiB objects)");
    println!("  CPU : {} ({})", specs.cpu, specs.cores);
    println!("  RAM : {} | OS: {}", specs.ram, specs.os);
    println!("  NVMe: {} ({})", specs.nvme_model, nvme_dir.display());
    println!("  GPU : {}", specs.gpu);
    println!("=========================================================================");

    println!("\n[1] DDR5 / System RAM — Pure Cryptographic Throughput ({secs}s sustained each):");
    let v1_seal = bench_sustained("QOBJ v1 Seal  (XChaCha20 + Serial SHA3)", dur, |_| {
        let (_, s) = seal_bytes(&pk, "bench/v1.sst", &payload_16m, &cfg_v1).unwrap();
        s.len()
    });
    let v1_open = bench_sustained("QOBJ v1 Open  (XChaCha20 + Serial SHA3)", dur, |_| {
        let (_, p) = open_bytes(&kp, "bench/v1.sst", &sealed_v1).unwrap();
        p.len()
    });
    let v2_seal = bench_sustained("QOBJ v2 Seal  (HW AES-256-GCM + Tree SHA3)", dur, |_| {
        let (_, s) =
            seal_bytes_with_epoch(&epoch_kek, "bench/v2.sst", &payload_16m, &cfg_v2).unwrap();
        s.len()
    });
    let v2_open = bench_sustained("QOBJ v2 Open  (HW AES-256-GCM + Tree SHA3)", dur, |_| {
        let (_, p) = open_bytes_with_epoch(&epoch_kek, "bench/v2.sst", &sealed_v2).unwrap();
        p.len()
    });

    // 10 KiB Small-Object IOPS (5s sustained)
    let small_pt = vec![0x33u8; 10 * 1024];
    let small_dur = Duration::from_secs((secs / 2).max(3));
    let start_s = Instant::now();
    let mut small_ops = 0u64;
    let mut phys_len = 0usize;
    while start_s.elapsed() < small_dur {
        let p = format!("kafka/t0/m-{small_ops}.bin");
        let (_, sb) = seal_bytes_with_epoch(&epoch_kek, &p, &small_pt, &cfg_v2)?;
        phys_len = sb.len();
        small_ops += 1;
    }
    let s_elapsed = start_s.elapsed().as_secs_f64();
    let small_ops_s = small_ops as f64 / s_elapsed;
    let small_amp = phys_len as f64 / 10240.0;
    println!(
        "  {:<44}: {:>8.0} ops/s | {} B ({:.2}x amp) in {:.2}s",
        "QOBJ v2 10 KiB Small-Obj Seal (RAM)", small_ops_s, phys_len, small_amp, s_elapsed
    );

    println!("\n[2] Local NVMe — End-to-End Seal+Write & Read+Open ({secs}s sustained each):");
    let paths: Vec<PathBuf> = (0..8)
        .map(|i| nvme_dir.join(format!("seg-{i:02}.qobj")))
        .collect();
    let nvme_write = bench_sustained("NVMe QOBJ v2 Seal + Disk Write (16 MiB)", dur, |i| {
        let (_, s) =
            seal_bytes_with_epoch(&epoch_kek, "nvme/seg.qobj", &payload_16m, &cfg_v2).unwrap();
        fs::write(&paths[i % paths.len()], &s).unwrap();
        s.len()
    });
    let nvme_read = bench_sustained("NVMe QOBJ v2 Disk Read + Open  (16 MiB)", dur, |i| {
        let raw = fs::read(&paths[i % paths.len()]).unwrap();
        let (_, p) = open_bytes_with_epoch(&epoch_kek, "nvme/seg.qobj", &raw).unwrap();
        p.len()
    });
    let _ = fs::remove_dir_all(&nvme_dir);

    println!("\n[3] GPU Acceleration Benchmark ({secs}s sustained via CUDA if available):");
    let gpu_res = run_gpu_benchmark(&workspace_root, secs);
    if let Some(ref g) = gpu_res {
        let vram_mibs: f64 = g
            .get("GPU_VRAM_KERNEL_MIBS")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0);
        let pcie_mibs: f64 = g
            .get("GPU_PCIE_E2E_MIBS")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0);
        println!(
            "  {:<44}: {:>8.1} MiB/s  ({:.2} GiB/s)",
            "GPU VRAM ChaCha20 Kernel (16 MiB)",
            vram_mibs,
            vram_mibs / 1024.0
        );
        println!(
            "  {:<44}: {:>8.1} MiB/s  ({:.2} GiB/s)",
            "GPU PCIe H2D + Kernel + D2H (16 MiB)",
            pcie_mibs,
            pcie_mibs / 1024.0
        );
    } else {
        println!("  Skipped (no CUDA `nvcc` + NVIDIA GPU available on this host).");
    }

    // Write auto-generated Markdown report to benchmarks/BENCHMARK_REPORT.md
    let report_dir = workspace_root.join("benchmarks");
    fs::create_dir_all(&report_dir)?;
    let report_path = report_dir.join("BENCHMARK_REPORT.md");
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let gpu_section = if let Some(ref g) = gpu_res {
        let vram_mibs: f64 = g
            .get("GPU_VRAM_KERNEL_MIBS")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0);
        let pcie_mibs: f64 = g
            .get("GPU_PCIE_E2E_MIBS")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0);
        let sm = g.get("GPU_SM_COUNT").map(String::as_str).unwrap_or("?");
        format!(
            "| **GPU VRAM ChaCha20 Kernel** (`{sm}` SMs, 16 MiB) | **{:.1} MiB/s** (`{:.2} GiB/s`) | `{:.1}×` vs. serial v1 |\n\
             | **GPU PCIe End-to-End** (H2D + Kernel + D2H, 16 MiB) | **{:.1} MiB/s** (`{:.2} GiB/s`) | `{:.1}×` vs. serial v1 |\n",
            vram_mibs,
            vram_mibs / 1024.0,
            vram_mibs / 242.3,
            pcie_mibs,
            pcie_mibs / 1024.0,
            pcie_mibs / 242.3
        )
    } else {
        "| **GPU Benchmark** | *Skipped (no CUDA GPU/nvcc)* | — |\n".to_string()
    };

    let report = format!(
        "# `pqc-qobj` Sustained Benchmark Report\n\n\
         **Run Timestamp (Unix):** `{ts}`  \n\
         **Sustained Window:** `{secs}s` per workload (`16 MiB` objects; `10 KiB` small-object IOPS)\n\n\
         ---\n\n\
         ## 1. Host Hardware & OS Baseline Specs\n\n\
         | Component | Detected Specification |\n\
         | :--- | :--- |\n\
         | **OS** | `{}` |\n\
         | **CPU** | `{}` ({}) |\n\
         | **System RAM** | `{}` |\n\
         | **NVMe Storage** | `{}` |\n\
         | **GPU** | `{}` |\n\
         | **Rust Toolchain** | `{}` (`--release`, `RUSTFLAGS=\"-C target-cpu=native\"`) |\n\n\
         ---\n\n\
         ## 2. Historical & QA Baseline Comparison\n\n\
         | Milestone / Workload | Measured Result | Improvement vs. Baseline |\n\
         | :--- | :--- | :--- |\n\
         | **QA Docker Legacy Baseline** *(10 KiB upload)* | `1,700,000 B` written (`170.0×` write amp), $O(N)$ slowdown | *Baseline* |\n\
         | **Pre-Tree-SHA3 Single-Threaded Baseline** *(`QOBJ v1` Seal / Open)* | `242.3 MiB/s` Seal / `251.6 MiB/s` Open | *Serial SHA3-256 ceiling* |\n\
         | **Current Run · `QOBJ v1` Seal** *(XChaCha20 + Serial SHA3)* | **{:.1} MiB/s** (`{:.2} GiB/s`, {} iters / {:.2}s) | `{:.2}×` vs. serial v1 |\n\
         | **Current Run · `QOBJ v1` Open** *(XChaCha20 + Serial SHA3)* | **{:.1} MiB/s** (`{:.2} GiB/s`, {} iters / {:.2}s) | `{:.2}×` vs. serial v1 |\n\
         | **Current Run · `QOBJ v2` Seal (RAM)** *(HW AES-256-GCM + EpochKek + Parallel Tree SHA3 + Zero-Copy)* | **{:.1} MiB/s** (`{:.2} GiB/s`, {} iters / {:.2}s) | **`{:.2}×`** vs. serial v1 |\n\
         | **Current Run · `QOBJ v2` Open (RAM)** *(HW AES-256-GCM + EpochKek + Parallel Tree SHA3)* | **{:.1} MiB/s** (`{:.2} GiB/s`, {} iters / {:.2}s) | **`{:.2}×`** vs. serial v1 |\n\
         | **Current Run · `QOBJ v2` `10 KiB` Small-Obj Seal** | **{:.0} ops/s** (`{} B`, **`{:.2}×`** write amp) | **`{:.0}×` less write amp** vs. QA Docker |\n\
         | **Current Run · NVMe `QOBJ v2` Seal + Write (16 MiB)** | **{:.1} MiB/s** (`{:.2} GiB/s`, {} iters / {:.2}s) | **`{:.2}×`** vs. serial v1 |\n\
         | **Current Run · NVMe `QOBJ v2` Read + Open (16 MiB)** | **{:.1} MiB/s** (`{:.2} GiB/s`, {} iters / {:.2}s) | **`{:.2}×`** vs. serial v1 |\n\
         {}\n\
         ---\n\n\
         ## 3. Reproduce on Your Hardware\n\n\
         ```bash\n\
         RUSTFLAGS=\"-C target-cpu=native\" cargo run --release --example sustained_bench -p pqc-qobj\n\
         ```\n",
        specs.os,
        specs.cpu,
        specs.cores,
        specs.ram,
        specs.nvme_model,
        specs.gpu,
        specs.rustc,
        v1_seal.mib_s,
        v1_seal.mib_s / 1024.0,
        v1_seal.iters,
        v1_seal.secs,
        v1_seal.mib_s / 242.3,
        v1_open.mib_s,
        v1_open.mib_s / 1024.0,
        v1_open.iters,
        v1_open.secs,
        v1_open.mib_s / 251.6,
        v2_seal.mib_s,
        v2_seal.mib_s / 1024.0,
        v2_seal.iters,
        v2_seal.secs,
        v2_seal.mib_s / 242.3,
        v2_open.mib_s,
        v2_open.mib_s / 1024.0,
        v2_open.iters,
        v2_open.secs,
        v2_open.mib_s / 251.6,
        small_ops_s,
        phys_len,
        small_amp,
        170.0 / small_amp,
        nvme_write.mib_s,
        nvme_write.mib_s / 1024.0,
        nvme_write.iters,
        nvme_write.secs,
        nvme_write.mib_s / 242.3,
        nvme_read.mib_s,
        nvme_read.mib_s / 1024.0,
        nvme_read.iters,
        nvme_read.secs,
        nvme_read.mib_s / 251.6,
        gpu_section
    );

    fs::write(&report_path, report)?;
    println!("\nWrote benchmark report -> {}", report_path.display());
    Ok(())
}
