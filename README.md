# `pqc-qobj` & `pqc-object-store`

Part of the [Hx4 Open-Source Primitives](https://0x307.com/crates), memory-safe Rust and WebAssembly cryptography built by 0x307. Both crates are `#![forbid(unsafe_code)]`.

Pure Post-Quantum, privacy-preserving object storage container (`QOBJ v1 / v2`) and drop-in `object_store::ObjectStore` + S3-equivalent HTTP/2 gateway for real-time streaming, data lakes, and sovereign storage (Kafka, Redpanda, Apache Flink, Apache Iceberg, Trino, DuckDB, and S3-compatible backends).

## Crates

| Crate | Description |
| :--- | :--- |
| [`pqc-qobj`](crates/pqc-qobj/Cargo.toml) | `QOBJ v1 / v2` random-access, parallel (`rayon`), streaming block-encrypted container (`ML-KEM-1024`, `EpochKek` 192 B compact header, `KMAC256`, `XChaCha20-Poly1305` / HW `AES-256-GCM`, LZ4, coarse DP size tiers, and `pqc-privacy` RS self-healing). |
| [`pqc-object-store`](crates/pqc-object-store/Cargo.toml) | Drop-in `object_store::ObjectStore` decorator with true $O(\text{BlockSize})$ streaming `MultipartUpload`, 1-RTT coalesced full reads, $O(1)$ range reads, atomic `PutMode::Create` fencing, and an Axum S3-equivalent HTTP/2 gateway (`s3-gateway` feature). |

## 0.2.7

- `pqc-qobj`: `QobjChunkBatchVerifier` and the CPU reference verifier check batches of `AES-256-GCM` + `SHA3-512` chunks in parallel. `verify_qobj_v2_frames_batch` does the same for whole serialized `QOBJ v2` objects.
- `pqc-object-store`: `EpochKeyResolver` and `InMemoryEpochKeyRing` let one store read objects sealed under several epochs. Reads of a revoked epoch fail with `EpochRevoked` (HTTP 410 from the gateway). Keys can also be granted and revoked per recipient. Once a resolver is installed it decides which keys may read and write, including the active one, so register the active epoch with it.
- `pqc-object-store`: `s3_router_with_auth` requires an ML-DSA-65 or ML-DSA-87 signature on every request. `s3_router` has no authentication and is for a single owner behind another login.

## 0.2.6

- `pqc-qobj`: `EpochKek::wrap_for_recipients` and `unwrap_from_recipients` wrap one epoch key to several `ML-KEM-1024` recipients.

## 0.2.5

Patch release for folder tools. Published `0.2.4` stays unchanged.

- `EpochKek::from_raw_kek` rebuilds an epoch from a folder KEK that was wrapped to more than one ML-KEM-1024 recipient. `encapsulate` remains bound to one recipient transcript.
- `QobjConfig::hx4fs_file` seals Hx4FS file objects as `AES-256-GCM`, uncompressed `64 KiB` blocks, with coarse padding so range reads stay block-local.
- `PqcStoreConfig::hx4fs_file` uses that profile. `StoreProfile` is unchanged, including Drive/Mail LZ4 + XChaCha.
- Drive-profile seal, open, range read, list, and overwrite are covered on a local directory backend.

FUSE and WinFsp stay out of these crates.

## Quick Start

```bash
# Run full workspace tests (including streaming multipart & live S3 HTTP gateway)
cargo test --workspace

# Build with hardware AES-NI / ARMv8 Crypto acceleration
RUSTFLAGS="-C target-cpu=native" cargo build --release --workspace
```

## License

Licensed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
