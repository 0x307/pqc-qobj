#![forbid(unsafe_code)]

//! `pqc-qobj` — **`QOBJ v1 / v2` Pure Post-Quantum Random-Access, Parallel & Streaming Object Container**.
//!
//! Part of the **Hx4 Open-Source Primitives** (`https://hx4.io/crates`) — built by `0x307`.
//!
//! ## Zero Classical Asymmetric Cryptography
//! - `ML-KEM-1024` (FIPS 203) per-object OR `EpochKek` FDEK encapsulation (`pqc-kem`)
//! - `KMAC256` & NIST SP 800-227 `kmac256_kem_kdf` (`pqc-certs`)
//! - `XChaCha20-Poly1305` (portable) or `AES-256-GCM` (hardware AES-NI / ARMv8 Crypto CE)
//! - `SHA3-256` / `SHA3-512` (FIPS 202)
//! - `pqc-privacy::erasure` object/stripe-level GF(2^8) Reed-Solomon self-healing

pub mod batch_verify;
pub mod codec;
pub mod crypto;
pub mod erasure;

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use batch_verify::{
    ChunkBatchVerdict, CpuQobjChunkBatchVerifier, QobjChunkBatchVerifier,
    QobjContainerBatchVerdict, QobjContainerFrameInput, VerifiedAes256GcmChunk,
    verify_chunks_batch_cpu, verify_qobj_v2_frames_batch,
};
pub use codec::{
    FLAG_CHAIN_LEDGER, FLAG_CIPHER_AES256GCM, FLAG_COMPRESSED_LZ4, FLAG_DP_BUCKET_PAD,
    FLAG_EPOCH_KEK, FLAG_STREAMING_TRAILER, FLAG_TENANT_SCOPE, FLAG_TREE_SHA3,
    QOBJ_COMPACT_HEADER_BYTES, QOBJ_HEADER_BYTES, QOBJ_MAGIC, QOBJ_TRAILER_BYTES,
    QOBJ_TRAILER_MAGIC, QOBJ_VERSION, QOBJ_VERSION_V2, QobjHeader, QobjStreamWriter, QobjTrailer,
    compute_padded_len, compute_tree_sha3_256, decrypt_physical_blocks_for_range, open_bytes,
    open_bytes_with_epoch, open_bytes_with_fdek, open_stream, seal_bytes, seal_bytes_with_epoch,
    seal_stream_seekable,
};
pub use crypto::{
    AEAD_TAG_BYTES, CipherSuite, EPOCH_KEK_WRAP_NONCE_BYTES, EpochKek, ML_KEM_1024_CT_BYTES,
    WRAPPED_EPOCH_KEK_BYTES, WrappedEpochKek, path_commitment, random_bytes, sha3_256, sha3_512,
};
pub use erasure::{
    DEFAULT_ARCHIVE_RS_K, DEFAULT_ARCHIVE_RS_N, QobjErasureShard, ReconstructedStripe,
    encode_rs_stripe, reconstruct_rs_stripe,
};

/// Default block size (`64 KiB` — balances S3 Range GET granularity with tiny 0.024% AEAD tag overhead).
pub const DEFAULT_BLOCK_SIZE: u32 = 64 * 1024;

#[derive(Debug, Error)]
pub enum QobjError {
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("invalid QOBJ format: {0}")]
    InvalidFormat(String),
    #[error("unsupported QOBJ version {0}")]
    UnsupportedVersion(u16),
    #[error("range {start}..{end} out of bounds for object length {len}")]
    RangeOutOfBounds { start: u64, end: u64, len: u64 },
    #[error("cryptographic error: {0}")]
    Crypto(String),
    #[error("TAMPER DETECTED: {0}")]
    TamperDetected(String),
    #[error("erasure coding error: {0}")]
    Erasure(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, QobjError>;

/// Size-class bucket padding policy applied at the object level (zero per-chunk ε-budget burn).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BucketPolicy {
    /// No padding beyond the exact payload length (minimum footprint, e.g. hot WAL / interactive mail).
    None,
    /// Round physical object size up to coarse tiers (`16 KiB`, `64 KiB`, `256 KiB`, `1 MiB`, `4 MiB`, `16 MiB`, `64 MiB`, then 64 MiB steps).
    CoarseTiers,
    /// Round physical object size up to an exact multiple of `bytes` (minimum `4096`).
    FixedMultiple(u64),
}

/// Optional compress-before-encrypt mode for `QOBJ`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompressionMode {
    /// Uncompressed blocks — preserves exact $O(1)$ random-access `get_range`.
    None,
    /// Pure-Rust LZ4 compress-before-encrypt (falls back to `None` automatically if data is incompressible).
    Lz4,
}

/// Configuration controlling how a `QOBJ v1 / v2` object is sealed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QobjConfig {
    pub block_size: u32,
    pub bucket_policy: BucketPolicy,
    pub compression: CompressionMode,
    pub cipher_suite: CipherSuite,
    pub key_epoch_id: [u8; 32],
    pub extra_flags: u16,
}

impl Default for QobjConfig {
    fn default() -> Self {
        Self {
            block_size: DEFAULT_BLOCK_SIZE,
            bucket_policy: BucketPolicy::CoarseTiers,
            compression: CompressionMode::None,
            cipher_suite: CipherSuite::XChaCha20Poly1305,
            key_epoch_id: [0u8; 32],
            extra_flags: 0,
        }
    }
}

impl QobjConfig {
    /// Preset for **HelixDB / SlateDB Data Lake** (uncompressed fixed-stride for $O(1)$ `get_range`, coarse size tiers).
    pub fn data_lake(key_epoch_id: [u8; 32]) -> Self {
        Self {
            block_size: DEFAULT_BLOCK_SIZE,
            bucket_policy: BucketPolicy::CoarseTiers,
            compression: CompressionMode::None,
            cipher_suite: CipherSuite::XChaCha20Poly1305,
            key_epoch_id,
            extra_flags: FLAG_TENANT_SCOPE,
        }
    }

    /// Preset for **High-Throughput Streaming Data Lakes (Kafka / Redpanda / Flink / Iceberg)**:
    /// Hardware-accelerated `AES-256-GCM` + `64 KiB` uncompressed blocks + zero padding for minimum write amp.
    pub fn streaming_high_throughput(key_epoch_id: [u8; 32]) -> Self {
        Self {
            block_size: DEFAULT_BLOCK_SIZE,
            bucket_policy: BucketPolicy::None,
            compression: CompressionMode::None,
            cipher_suite: CipherSuite::Aes256Gcm,
            key_epoch_id,
            extra_flags: FLAG_TENANT_SCOPE,
        }
    }

    /// Preset for **ledger WAL/SSTables** (`16 KiB` blocks, zero padding, `FLAG_CHAIN_LEDGER`).
    pub fn chain_ledger(key_epoch_id: [u8; 32]) -> Self {
        Self {
            block_size: 16 * 1024,
            bucket_policy: BucketPolicy::None,
            compression: CompressionMode::None,
            cipher_suite: CipherSuite::XChaCha20Poly1305,
            key_epoch_id,
            extra_flags: FLAG_CHAIN_LEDGER,
        }
    }

    /// Preset for **Drive / Mail files** (LZ4 compress-before-encrypt + coarse DP bucket padding).
    pub fn drive_file(key_epoch_id: [u8; 32]) -> Self {
        Self {
            block_size: DEFAULT_BLOCK_SIZE,
            bucket_policy: BucketPolicy::CoarseTiers,
            compression: CompressionMode::Lz4,
            cipher_suite: CipherSuite::XChaCha20Poly1305,
            key_epoch_id,
            extra_flags: 0,
        }
    }

    /// Preset for **streaming / seekable media** (`CompressionMode::None` for instant $O(1)$ byte-range scrubbing).
    pub fn drive_streamable(key_epoch_id: [u8; 32]) -> Self {
        Self {
            block_size: DEFAULT_BLOCK_SIZE,
            bucket_policy: BucketPolicy::CoarseTiers,
            compression: CompressionMode::None,
            cipher_suite: CipherSuite::XChaCha20Poly1305,
            key_epoch_id,
            extra_flags: 0,
        }
    }

    /// Preset for **Hx4FS file objects**: `AES-256-GCM`, uncompressed `64 KiB` blocks, coarse padding.
    ///
    /// Drive/Mail keeps LZ4 + XChaCha. Hx4FS file bytes stay uncompressed so range reads stay
    /// block-local. Folder tools wrap a shared epoch KEK and seal with this profile.
    pub fn hx4fs_file(key_epoch_id: [u8; 32]) -> Self {
        Self {
            block_size: DEFAULT_BLOCK_SIZE,
            bucket_policy: BucketPolicy::CoarseTiers,
            compression: CompressionMode::None,
            cipher_suite: CipherSuite::Aes256Gcm,
            key_epoch_id,
            extra_flags: 0,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !(4096..=4 * 1024 * 1024).contains(&self.block_size) {
            return Err(QobjError::InvalidInput(format!(
                "block_size {} must be between 4 KiB and 4 MiB",
                self.block_size
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use pqc_kem::fips203::MlKem1024Keypair;
    use rand::rngs::OsRng;

    use super::*;

    #[test]
    fn roundtrip_v1_and_random_access_range_reads() {
        let kp = MlKem1024Keypair::generate(&mut OsRng).unwrap();
        let pk = kp.public_key();
        let cfg = QobjConfig::data_lake([0x42; 32]);

        let plaintext: Vec<u8> = (0..(210 * 1024)).map(|i| (i % 251) as u8).collect();
        let (header, sealed) = seal_bytes(&pk, "db/sst/000042.sst", &plaintext, &cfg).unwrap();

        assert_eq!(header.version, QOBJ_VERSION);
        assert_eq!(header.header_bytes(), QOBJ_HEADER_BYTES);
        assert_eq!(header.plaintext_len, plaintext.len() as u64);
        assert_eq!(header.padded_len, 256 * 1024);

        let (parsed, opened) = open_bytes(&kp, "db/sst/000042.sst", &sealed).unwrap();
        assert_eq!(parsed, header);
        assert_eq!(opened.as_slice(), plaintext.as_slice());

        let fdek = parsed.verify_and_unlock(&kp, "db/sst/000042.sst").unwrap();
        let range = 60_000u64..140_000u64;
        let (phys_range, first_blk, last_blk) =
            parsed.physical_range_for_logical(range.clone()).unwrap();
        let partial = decrypt_physical_blocks_for_range(
            &parsed,
            &fdek,
            range.clone(),
            first_blk,
            last_blk,
            &sealed[phys_range.start as usize..phys_range.end as usize],
        )
        .unwrap();
        assert_eq!(partial.as_slice(), &plaintext[60_000..140_000]);
    }

    #[test]
    fn roundtrip_v2_aes256gcm_and_epoch_kek_compact_192b_header() {
        let kp = MlKem1024Keypair::generate(&mut OsRng).unwrap();
        let pk = kp.public_key();
        let epoch_id = [0x99; 32];
        let epoch_enc = EpochKek::encapsulate(&pk, epoch_id).unwrap();
        let epoch_dec = EpochKek::decapsulate(&kp, epoch_id, epoch_enc.ml_kem_1024_ct).unwrap();

        let cfg = QobjConfig::streaming_high_throughput(epoch_id);
        let plaintext: Vec<u8> = (0..(512 * 1024 + 123)).map(|i| (i % 253) as u8).collect();
        let (hdr, sealed) =
            seal_bytes_with_epoch(&epoch_enc, "kafka/topic-0/seg-001.log", &plaintext, &cfg)
                .unwrap();

        assert_eq!(hdr.version, QOBJ_VERSION_V2);
        assert_eq!(hdr.header_bytes(), QOBJ_COMPACT_HEADER_BYTES);
        assert!(hdr.is_epoch_kek());
        assert_eq!(hdr.cipher_suite(), CipherSuite::Aes256Gcm);

        let (parsed, opened) =
            open_bytes_with_epoch(&epoch_dec, "kafka/topic-0/seg-001.log", &sealed).unwrap();
        assert_eq!(parsed, hdr);
        assert_eq!(opened.as_slice(), plaintext.as_slice());

        // Path swap fails closed
        assert!(matches!(
            open_bytes_with_epoch(&epoch_dec, "kafka/topic-0/seg-002.log", &sealed),
            Err(QobjError::TamperDetected(_))
        ));
    }

    #[test]
    fn epoch_kek_from_raw_folder_key_roundtrip() {
        let epoch_id = [0x42; 32];
        let folder_kek = [0x24; 32];
        let epoch = EpochKek::from_raw_kek(epoch_id, folder_kek);
        let cfg = QobjConfig::hx4fs_file(epoch_id);
        let plaintext = b"hx4fs folder object";
        let (hdr, sealed) = seal_bytes_with_epoch(&epoch, "obj/demo", plaintext, &cfg).unwrap();
        assert_eq!(hdr.cipher_suite(), CipherSuite::Aes256Gcm);
        let opened_epoch = EpochKek::from_raw_kek(epoch_id, folder_kek);
        let (_, opened) = open_bytes_with_epoch(&opened_epoch, "obj/demo", &sealed).unwrap();
        assert_eq!(opened.as_slice(), plaintext);
        let wrong = EpochKek::from_raw_kek(epoch_id, [0x25; 32]);
        assert!(open_bytes_with_epoch(&wrong, "obj/demo", &sealed).is_err());
    }

    #[test]
    fn hx4fs_file_range_read_and_drive_stays_lz4() {
        let epoch_id = [0x51; 32];
        let epoch = EpochKek::from_raw_kek(epoch_id, [0x52; 32]);
        let cfg = QobjConfig::hx4fs_file(epoch_id);
        assert_eq!(cfg.cipher_suite, CipherSuite::Aes256Gcm);
        assert_eq!(cfg.compression, CompressionMode::None);

        let plaintext: Vec<u8> = (0..70_000).map(|i| (i % 251) as u8).collect();
        let (hdr, sealed) = seal_bytes_with_epoch(&epoch, "obj/big", &plaintext, &cfg).unwrap();
        assert!(!hdr.is_lz4_compressed());
        assert_eq!(hdr.cipher_suite(), CipherSuite::Aes256Gcm);
        let (_, opened) = open_bytes_with_epoch(&epoch, "obj/big", &sealed).unwrap();
        assert_eq!(opened.as_slice(), plaintext.as_slice());

        let fdek = hdr.verify_and_unlock_with_epoch(&epoch, "obj/big").unwrap();
        let range = 65_530u64..65_550u64;
        let (phys, first, last) = hdr.physical_range_for_logical(range.clone()).unwrap();
        let slice = decrypt_physical_blocks_for_range(
            &hdr,
            &fdek,
            range.clone(),
            first,
            last,
            &sealed[phys.start as usize..phys.end as usize],
        )
        .unwrap();
        assert_eq!(slice.as_slice(), &plaintext[65_530..65_550]);

        let drive = QobjConfig::drive_file(epoch_id);
        assert_eq!(drive.compression, CompressionMode::Lz4);
        assert_eq!(drive.cipher_suite, CipherSuite::XChaCha20Poly1305);
        let kp = MlKem1024Keypair::generate(&mut OsRng).unwrap();
        let compressible = br#"{"event":"drive"}"#.repeat(200);
        let (drive_hdr, _) =
            seal_bytes(&kp.public_key(), "/docs/drive.json", &compressible, &drive).unwrap();
        assert!(drive_hdr.is_lz4_compressed());
        assert!(drive_hdr.physical_range_for_logical(0..8).is_err());
    }

    #[test]
    fn streaming_multipart_writer_roundtrip_and_range_read() {
        let kp = MlKem1024Keypair::generate(&mut OsRng).unwrap();
        let pk = kp.public_key();
        let epoch_id = [0xAB; 32];
        let epoch_kek = EpochKek::encapsulate(&pk, epoch_id).unwrap();
        let cfg = QobjConfig::streaming_high_throughput(epoch_id);

        let mut writer =
            QobjStreamWriter::new_with_epoch(&epoch_kek, "flink/chk-42/part-0.sst", &cfg).unwrap();

        // Feed irregular chunk sizes across 400 KiB without buffering full object
        let total_plain: Vec<u8> = (0..(400 * 1024 + 777))
            .map(|i| ((i * 7) % 251) as u8)
            .collect();
        let mut wire = Vec::new();
        for chunk in total_plain.chunks(17_777) {
            wire.extend_from_slice(&writer.write_chunk(chunk).unwrap());
        }
        let (final_hdr, tail) = writer.finish().unwrap();
        wire.extend_from_slice(&tail);

        assert!(final_hdr.is_streaming_trailer());
        assert_eq!(final_hdr.plaintext_len, total_plain.len() as u64);

        let (opened_hdr, opened) =
            open_bytes_with_epoch(&epoch_kek, "flink/chk-42/part-0.sst", &wire).unwrap();
        assert_eq!(opened.as_slice(), total_plain.as_slice());
        assert_eq!(opened_hdr.plaintext_len, total_plain.len() as u64);

        // Random-access range read ALSO works on streamed objects!
        let fdek = opened_hdr
            .verify_and_unlock_with_epoch(&epoch_kek, "flink/chk-42/part-0.sst")
            .unwrap();
        let range = 100_000u64..250_000u64;
        let (pr, fb, lb) = opened_hdr
            .physical_range_for_logical(range.clone())
            .unwrap();
        let slice = decrypt_physical_blocks_for_range(
            &opened_hdr,
            &fdek,
            range,
            fb,
            lb,
            &wire[pr.start as usize..pr.end as usize],
        )
        .unwrap();
        assert_eq!(slice.as_slice(), &total_plain[100_000..250_000]);
    }

    /// Every header and trailer byte must be covered by the MAC. Bytes the encoder writes as
    /// zero (reserved areas, and the length fields of a streaming header) are refused when set.
    #[test]
    fn non_canonical_header_and_trailer_bytes_are_refused() {
        let kp = MlKem1024Keypair::generate(&mut OsRng).unwrap();
        let pk = kp.public_key();

        // Full 2048-byte header: reserved bytes [1724..2016].
        let plaintext: Vec<u8> = (0..20_000).map(|i| (i % 251) as u8).collect();
        let (_, sealed) = seal_bytes(
            &pk,
            "a/full.bin",
            &plaintext,
            &QobjConfig::data_lake([1; 32]),
        )
        .unwrap();
        assert!(open_bytes(&kp, "a/full.bin", &sealed).is_ok());
        for pos in [1724usize, 1900, 2015] {
            let mut bad = sealed.clone();
            bad[pos] ^= 0x01;
            assert!(
                open_bytes(&kp, "a/full.bin", &bad).is_err(),
                "full header byte {pos} changed but the object still opened"
            );
        }

        // Compact 192-byte header: reserved bytes [156..160].
        let epoch_id = [2; 32];
        let epoch = EpochKek::encapsulate(&pk, epoch_id).unwrap();
        let (_, compact) = seal_bytes_with_epoch(
            &epoch,
            "a/compact.bin",
            &plaintext,
            &QobjConfig::streaming_high_throughput(epoch_id),
        )
        .unwrap();
        assert!(open_bytes_with_epoch(&epoch, "a/compact.bin", &compact).is_ok());
        for pos in [156usize, 159] {
            let mut bad = compact.clone();
            bad[pos] ^= 0x01;
            assert!(
                open_bytes_with_epoch(&epoch, "a/compact.bin", &bad).is_err(),
                "compact header byte {pos} changed but the object still opened"
            );
        }

        // Streaming object: header length fields [12..68] and trailer reserved bytes [52..64].
        let mut writer = QobjStreamWriter::new_with_epoch(
            &epoch,
            "a/stream.bin",
            &QobjConfig::streaming_high_throughput(epoch_id),
        )
        .unwrap();
        let mut wire = writer.write_chunk(&plaintext).unwrap();
        let (_, tail) = writer.finish().unwrap();
        wire.extend_from_slice(&tail);
        assert!(open_bytes_with_epoch(&epoch, "a/stream.bin", &wire).is_ok());
        let trailer_start = wire.len() - QOBJ_TRAILER_BYTES;
        for pos in [12usize, 40, 67, trailer_start + 52, trailer_start + 63] {
            let mut bad = wire.clone();
            bad[pos] ^= 0x01;
            assert!(
                open_bytes_with_epoch(&epoch, "a/stream.bin", &bad).is_err(),
                "streaming byte {pos} changed but the object still opened"
            );
        }
    }

    #[test]
    fn lz4_and_seekable_stream_and_rs_self_heal() {
        let kp = MlKem1024Keypair::generate(&mut OsRng).unwrap();
        let pk = kp.public_key();
        let compressible = br#"{"event":"telemetry","status":"ok"}"#.repeat(4000);
        let cfg = QobjConfig::drive_file([0x77; 32]);
        let (hdr, sealed) = seal_bytes(&pk, "/docs/events.json", &compressible, &cfg).unwrap();
        assert!(hdr.is_lz4_compressed());
        let (_, opened) = open_bytes(&kp, "/docs/events.json", &sealed).unwrap();
        assert_eq!(opened.as_slice(), compressible.as_slice());

        let mut out_buf = Cursor::new(Vec::new());
        seal_stream_seekable(
            &pk,
            "/media/video.bin",
            Cursor::new(&compressible),
            compressible.len() as u64,
            &mut out_buf,
            &QobjConfig::drive_streamable([0x77; 32]),
        )
        .unwrap();
        let mut recovered = Vec::new();
        open_stream(
            &kp,
            "/media/video.bin",
            Cursor::new(out_buf.into_inner()),
            &mut recovered,
        )
        .unwrap();
        assert_eq!(recovered, compressible);

        let obj_id = sha3_256(b"/docs/events.json");
        let stripe_hash = sha3_256(&sealed);
        let shards = encode_rs_stripe(obj_id, 0, &sealed, 6, 8).unwrap();
        let mut damaged: Vec<Option<QobjErasureShard>> = shards.into_iter().map(Some).collect();
        damaged[0] = None;
        damaged[3].as_mut().unwrap().data[5] ^= 0xFF;
        let rebuilt = reconstruct_rs_stripe(&obj_id, &stripe_hash, &damaged).unwrap();
        assert!(rebuilt.healed);
        assert_eq!(rebuilt.bytes, sealed);
    }

    #[test]
    fn multi_recipient_epoch_kek_zero_copy_wrap_unwrap_and_fail_closed() {
        let alice = MlKem1024Keypair::generate(&mut OsRng).unwrap();
        let bob = MlKem1024Keypair::generate(&mut OsRng).unwrap();
        let carol_unauth = MlKem1024Keypair::generate(&mut OsRng).unwrap();

        let epoch_id = [0xD3; 32];
        let shared_epoch = EpochKek::generate_shared(epoch_id);
        let cfg = QobjConfig::streaming_high_throughput(epoch_id);
        let plaintext = b"zero-copy multi-recipient QOBJ v2 parquet payload";
        let (hdr, sealed) = seal_bytes_with_epoch(
            &shared_epoch,
            "shares/table/part-0.parquet",
            plaintext,
            &cfg,
        )
        .unwrap();
        assert_eq!(hdr.cipher_suite(), CipherSuite::Aes256Gcm);

        let aad = b"share-001|dataset-a";
        let alice_pk = alice.public_key();
        let bob_pk = bob.public_key();
        let wrapped = shared_epoch
            .wrap_for_recipients(
                &[("did:aethel:alice", &alice_pk), ("did:aethel:bob", &bob_pk)],
                aad,
            )
            .unwrap();
        assert_eq!(wrapped.len(), 2);
        assert_eq!(wrapped[0].kem_ciphertext.len(), ML_KEM_1024_CT_BYTES);
        assert_eq!(wrapped[0].wrapped_kek.len(), WRAPPED_EPOCH_KEK_BYTES);

        // Both Alice and Bob unwrap the identical EpochKek and decrypt the exact same ciphertext
        let alice_epoch = EpochKek::unwrap_from_recipients(&alice, &wrapped, aad).unwrap();
        let bob_epoch = EpochKek::unwrap_from_recipients(&bob, &wrapped, aad).unwrap();
        assert_eq!(*alice_epoch.raw_kek_bytes(), *shared_epoch.raw_kek_bytes());
        assert_eq!(*bob_epoch.raw_kek_bytes(), *shared_epoch.raw_kek_bytes());

        let (_, pt_a) =
            open_bytes_with_epoch(&alice_epoch, "shares/table/part-0.parquet", &sealed).unwrap();
        let (_, pt_b) =
            open_bytes_with_epoch(&bob_epoch, "shares/table/part-0.parquet", &sealed).unwrap();
        assert_eq!(pt_a.as_slice(), plaintext);
        assert_eq!(pt_b.as_slice(), plaintext);

        // Unauthorized Carol fails closed
        assert!(matches!(
            EpochKek::unwrap_from_recipients(&carol_unauth, &wrapped, aad),
            Err(QobjError::TamperDetected(_))
        ));

        // Wrong AAD fails closed
        assert!(matches!(
            EpochKek::unwrap_from_recipient(&alice, &wrapped[0], b"wrong-aad"),
            Err(QobjError::TamperDetected(_))
        ));

        // Tampering with recipient_id, key_epoch_id, wrap_nonce, kem_ciphertext, or wrapped_kek fails closed
        let mut bad_recipient = wrapped[0].clone();
        bad_recipient.recipient_id = "did:aethel:eve".into();
        assert!(matches!(
            EpochKek::unwrap_from_recipient(&alice, &bad_recipient, aad),
            Err(QobjError::TamperDetected(_))
        ));

        let mut bad_epoch = wrapped[0].clone();
        bad_epoch.key_epoch_id[0] ^= 0x01;
        assert!(matches!(
            EpochKek::unwrap_from_recipient(&alice, &bad_epoch, aad),
            Err(QobjError::TamperDetected(_))
        ));

        let mut bad_nonce = wrapped[0].clone();
        bad_nonce.wrap_nonce[0] ^= 0x80;
        assert!(matches!(
            EpochKek::unwrap_from_recipient(&alice, &bad_nonce, aad),
            Err(QobjError::TamperDetected(_))
        ));

        let mut bad_ct = wrapped[0].clone();
        bad_ct.kem_ciphertext[10] ^= 0x01;
        assert!(matches!(
            EpochKek::unwrap_from_recipient(&alice, &bad_ct, aad),
            Err(QobjError::TamperDetected(_))
        ));

        let mut bad_wrapped = wrapped[0].clone();
        bad_wrapped.wrapped_kek[0] ^= 0x01;
        assert!(matches!(
            EpochKek::unwrap_from_recipient(&alice, &bad_wrapped, aad),
            Err(QobjError::TamperDetected(_))
        ));

        // Empty list & duplicate recipient_id fail closed
        assert!(matches!(
            shared_epoch.wrap_for_recipients(&[], aad),
            Err(QobjError::InvalidInput(_))
        ));
        assert!(matches!(
            shared_epoch.wrap_for_recipients(
                &[
                    ("did:aethel:alice", &alice_pk),
                    ("did:aethel:alice", &bob_pk)
                ],
                aad
            ),
            Err(QobjError::InvalidInput(_))
        ));
    }
}
