# `pqc-qobj` & `pqc-object-store`

Part of the [Hx4 Open-Source Primitives](https://0x307.com/crates), memory-safe Rust and WebAssembly cryptography built by 0x307. Both crates are `#![forbid(unsafe_code)]`.

Pure Post-Quantum, privacy-preserving object storage container (`QOBJ v1 / v2`) and drop-in `object_store::ObjectStore` + S3-equivalent HTTP/2 gateway for real-time streaming, data lakes, and sovereign storage (Kafka, Redpanda, Apache Flink, Apache Iceberg, Trino, DuckDB, and S3-compatible backends).

## Crates

| Crate | Description |
| :--- | :--- |
| [`pqc-qobj`](crates/pqc-qobj/Cargo.toml) | `QOBJ v1 / v2` random-access, parallel (`rayon`), streaming block-encrypted container (`ML-KEM-1024`, `EpochKek` 192 B compact header, `KMAC256`, `XChaCha20-Poly1305` / HW `AES-256-GCM`, LZ4, coarse DP size tiers, and `pqc-privacy` RS self-healing). |
| [`pqc-object-store`](crates/pqc-object-store/Cargo.toml) | Drop-in `object_store::ObjectStore` decorator with true $O(\text{BlockSize})$ streaming `MultipartUpload`, 1-RTT coalesced full reads, $O(1)$ range reads, atomic `PutMode::Create` fencing, and an Axum S3-equivalent HTTP/2 gateway (`s3-gateway` feature). |

## Quick Start

```bash
# Run full workspace tests (including streaming multipart & live S3 HTTP gateway)
cargo test --workspace

# Build with hardware AES-NI / ARMv8 Crypto acceleration
RUSTFLAGS="-C target-cpu=native" cargo build --release --workspace
```

## License

Licensed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
