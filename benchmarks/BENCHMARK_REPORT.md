# `pqc-qobj` Sustained Benchmark Report

**Run Timestamp (Unix):** `1797365440`  
**Sustained Window:** `10s` per workload (`16 MiB` objects; `10 KiB` small-object IOPS)

---

## 1. Host Hardware & OS Baseline Specs

| Component | Detected Specification |
| :--- | :--- |
| **OS** | `Microsoft Windows 11 Pro (Build 26300)` |
| **CPU** | `AMD Ryzen 9 9950X 16-Core Processor` (16 physical / 32 logical) |
| **System RAM** | `61.3 GiB` |
| **NVMe Storage** | `Samsung SSD 9100 PRO 2TB` |
| **GPU** | `NVIDIA GeForce RTX 5070 Ti (16303 MiB, Driver 610.88, PCIe Gen5 x16)` |
| **Rust Toolchain** | `rustc 1.97.0 (2d8144b78 2026-07-07)` (`--release`, `RUSTFLAGS="-C target-cpu=native"`) |

---

## 2. Historical & QA Baseline Comparison

| Milestone / Workload | Measured Result | Improvement vs. Baseline |
| :--- | :--- | :--- |
| **QA Docker Legacy Baseline** *(10 KiB upload)* | `1,700,000 B` written (`170.0×` write amp), $O(N)$ slowdown | *Baseline* |
| **Pre-Tree-SHA3 Single-Threaded Baseline** *(`QOBJ v1` Seal / Open)* | `242.3 MiB/s` Seal / `251.6 MiB/s` Open | *Serial SHA3-256 ceiling* |
| **Current Run · `QOBJ v1` Seal** *(XChaCha20 + Serial SHA3)* | **282.4 MiB/s** (`0.28 GiB/s`, 177 iters / 10.03s) | `1.17×` vs. serial v1 |
| **Current Run · `QOBJ v1` Open** *(XChaCha20 + Serial SHA3)* | **252.2 MiB/s** (`0.25 GiB/s`, 158 iters / 10.02s) | `1.00×` vs. serial v1 |
| **Current Run · `QOBJ v2` Seal (RAM)** *(HW AES-256-GCM + EpochKek + Parallel Tree SHA3 + Zero-Copy)* | **2675.6 MiB/s** (`2.61 GiB/s`, 1673 iters / 10.01s) | **`11.04×`** vs. serial v1 |
| **Current Run · `QOBJ v2` Open (RAM)** *(HW AES-256-GCM + EpochKek + Parallel Tree SHA3)* | **1208.3 MiB/s** (`1.18 GiB/s`, 756 iters / 10.01s) | **`4.80×`** vs. serial v1 |
| **Current Run · `QOBJ v2` `10 KiB` Small-Obj Seal** | **22548 ops/s** (`10448 B`, **`1.02×`** write amp) | **`167×` less write amp** vs. QA Docker |
| **Current Run · NVMe `QOBJ v2` Seal + Write (16 MiB)** | **1182.7 MiB/s** (`1.15 GiB/s`, 740 iters / 10.01s) | **`4.88×`** vs. serial v1 |
| **Current Run · NVMe `QOBJ v2` Read + Open (16 MiB)** | **871.0 MiB/s** (`0.85 GiB/s`, 545 iters / 10.01s) | **`3.46×`** vs. serial v1 |
| **GPU VRAM ChaCha20 Kernel** (`70` SMs, 16 MiB, 94,631 iters / 10s) | **151,408.5 MiB/s** (`147.86 GiB/s`) | **`624.9×`** vs. serial v1 |
| **GPU PCIe Gen5 End-to-End** (Pinned DDR5 → H2D + Kernel + D2H, 16 MiB, 10,996 iters / 10s) | **17,593.2 MiB/s** (`17.18 GiB/s`) | **`72.6×`** vs. serial v1 |

---

## 3. Reproduce on Your Hardware

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --release --example sustained_bench -p pqc-qobj
```
