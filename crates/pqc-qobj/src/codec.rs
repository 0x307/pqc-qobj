//! `QOBJ v1 / v2` fixed-header, block-aligned codec supporting:
//! - Full `QOBJ v1` backward compatibility (`2048 B` per-object `ML-KEM-1024` header)
//! - `QOBJ v2` compact `192 B` `EpochKek` header (`FLAG_EPOCH_KEK`) for < 1 µs small-object sealing
//! - Hardware-accelerated `AES-256-GCM` (`FLAG_CIPHER_AES256GCM`) & `XChaCha20-Poly1305`
//! - Multi-core `rayon` parallel block sealing/opening (`>= 4` blocks)
//! - True $O(\text{BlockSize})$ streaming multipart writer (`QobjStreamWriter`) with authenticated
//!   96-byte `QOBJ_TRAILER` (`FLAG_STREAMING_TRAILER`) — zero full-object RAM buffering!

use std::io::{Read, Write};
use std::ops::Range;

use pqc_kem::{fips203::MlKem1024Keypair, types::KemPublicKey};
use rayon::prelude::*;
use sha3::{Digest, Sha3_256};
use zeroize::Zeroizing;

use crate::crypto::{
    AEAD_TAG_BYTES, CipherSuite, EpochKek, ML_KEM_1024_CT_BYTES, build_block_aad,
    compute_header_mac, compute_trailer_mac, ct_eq_32, decapsulate_object_fdek,
    derive_block_key_and_nonce, encapsulate_object_fdek, open_block_with_cipher, path_commitment,
    random_bytes, seal_block_with_cipher,
};
use crate::{BucketPolicy, CompressionMode, QobjConfig, QobjError, Result};

/// Fixed 4-byte magic identifying a `QOBJ` container.
pub const QOBJ_MAGIC: [u8; 4] = *b"QOBJ";

/// Fixed 4-byte magic identifying a `QOBJ v2` streaming trailer.
pub const QOBJ_TRAILER_MAGIC: [u8; 4] = *b"QEND";

/// Legacy `QOBJ v1` container version (2048 B header).
pub const QOBJ_VERSION: u16 = 1;

/// `QOBJ v2` container version (supports `AES-256-GCM`, `EpochKek` 192 B header, streaming trailer).
pub const QOBJ_VERSION_V2: u16 = 2;

/// Fixed `QOBJ` full header length in bytes (with embedded 1,568 B `ML-KEM-1024` ciphertext).
pub const QOBJ_HEADER_BYTES: usize = 2048;

/// Fixed `QOBJ v2` compact header length in bytes (`FLAG_EPOCH_KEK` — no embedded KEM ciphertext).
pub const QOBJ_COMPACT_HEADER_BYTES: usize = 192;

/// Fixed `QOBJ v2` authenticated streaming trailer length in bytes (`FLAG_STREAMING_TRAILER`).
pub const QOBJ_TRAILER_BYTES: usize = 96;

/// Header flag: coarse DP size-class bucket padding is active.
pub const FLAG_DP_BUCKET_PAD: u16 = 1 << 0;
/// Header flag: payload was LZ4-compressed before block encryption.
pub const FLAG_COMPRESSED_LZ4: u16 = 1 << 1;
/// Header flag: payload carries a tenant `DataScope` epoch binding.
pub const FLAG_TENANT_SCOPE: u16 = 1 << 2;
/// Header flag: object belongs to a deterministic blockchain ledger profile.
pub const FLAG_CHAIN_LEDGER: u16 = 1 << 3;
/// Header flag (`v2`): blocks encrypted with hardware-accelerated `AES-256-GCM` (else `XChaCha20-Poly1305`).
pub const FLAG_CIPHER_AES256GCM: u16 = 1 << 4;
/// Header flag (`v2`): compact 192-byte header using `EpochKek` KDF instead of per-object ML-KEM-1024.
pub const FLAG_EPOCH_KEK: u16 = 1 << 5;
/// Header flag (`v2`): unknown-length streaming multipart object closed by a 96-byte `QobjTrailer`.
pub const FLAG_STREAMING_TRAILER: u16 = 1 << 6;
/// Header flag (`v2`): `plaintext_sha3_256` is a parallel FIPS 202 `SHA3-256` block-tree root
/// (`SHA3-256("PQC_QOBJ_TREE_SHA3_V2" || block_count_le || leaf_0 || ...)`), enabling multi-GiB/s
/// parallel hashing & verification across all CPU cores.
pub const FLAG_TREE_SHA3: u16 = 1 << 7;

const PARALLEL_BLOCK_THRESHOLD: u64 = 4;

/// Parsed, authenticated `QOBJ v1 / v2` header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QobjHeader {
    pub version: u16,
    pub flags: u16,
    pub block_size: u32,
    /// Original uncompressed logical length reported to callers (`head()`).
    pub plaintext_len: u64,
    /// Length of the pre-padding logical stream inside blocks (`== plaintext_len` when uncompressed).
    pub stored_len: u64,
    /// Bucket-rounded logical length covered by encrypted blocks (`>= stored_len`).
    pub padded_len: u64,
    /// SHA3-256 digest of the original uncompressed plaintext (verified on full reads).
    pub plaintext_sha3_256: [u8; 32],
    pub nonce_seed: [u8; 24],
    pub path_commit: [u8; 32],
    pub key_epoch_id: [u8; 32],
    /// Embedded `ML-KEM-1024` ciphertext (zeroed when `FLAG_EPOCH_KEK` is set).
    pub ml_kem_1024_ct: [u8; ML_KEM_1024_CT_BYTES],
    pub header_mac: [u8; 32],
}

/// Authenticated 96-byte trailer closing a `FLAG_STREAMING_TRAILER` object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QobjTrailer {
    pub plaintext_len: u64,
    pub total_blocks: u64,
    pub plaintext_sha3_256: [u8; 32],
    pub trailer_mac: [u8; 32],
}

impl QobjTrailer {
    fn encode_prefix(&self) -> [u8; QOBJ_TRAILER_BYTES - 32] {
        let mut buf = [0u8; QOBJ_TRAILER_BYTES - 32];
        buf[0..4].copy_from_slice(&QOBJ_TRAILER_MAGIC);
        buf[4..12].copy_from_slice(&self.plaintext_len.to_le_bytes());
        buf[12..20].copy_from_slice(&self.total_blocks.to_le_bytes());
        buf[20..52].copy_from_slice(&self.plaintext_sha3_256);
        // [52..64] reserved zero-filled
        buf
    }

    pub fn to_bytes(&self) -> [u8; QOBJ_TRAILER_BYTES] {
        let mut out = [0u8; QOBJ_TRAILER_BYTES];
        let prefix = self.encode_prefix();
        out[..QOBJ_TRAILER_BYTES - 32].copy_from_slice(&prefix);
        out[QOBJ_TRAILER_BYTES - 32..].copy_from_slice(&self.trailer_mac);
        out
    }

    pub fn parse_and_verify(bytes: &[u8], fdek: &[u8; 32]) -> Result<Self> {
        if bytes.len() < QOBJ_TRAILER_BYTES {
            return Err(QobjError::InvalidFormat(format!(
                "QOBJ streaming trailer truncated: {} < {QOBJ_TRAILER_BYTES}",
                bytes.len()
            )));
        }
        if bytes[0..4] != QOBJ_TRAILER_MAGIC {
            return Err(QobjError::TamperDetected(
                "invalid QOBJ streaming trailer magic".into(),
            ));
        }
        let plaintext_len = u64::from_le_bytes(bytes[4..12].try_into().unwrap());
        let total_blocks = u64::from_le_bytes(bytes[12..20].try_into().unwrap());
        let mut plaintext_sha3_256 = [0u8; 32];
        plaintext_sha3_256.copy_from_slice(&bytes[20..52]);
        let mut trailer_mac = [0u8; 32];
        trailer_mac.copy_from_slice(&bytes[QOBJ_TRAILER_BYTES - 32..QOBJ_TRAILER_BYTES]);
        if bytes[52..QOBJ_TRAILER_BYTES - 32].iter().any(|&b| b != 0) {
            return Err(QobjError::InvalidFormat(
                "non-canonical QOBJ streaming trailer: reserved bytes are not zero".into(),
            ));
        }

        let trailer = Self {
            plaintext_len,
            total_blocks,
            plaintext_sha3_256,
            trailer_mac,
        };
        let expected_mac = compute_trailer_mac(fdek, &trailer.encode_prefix());
        if !ct_eq_32(&trailer.trailer_mac, &expected_mac) {
            return Err(QobjError::TamperDetected(
                "QOBJ streaming trailer KMAC256 verification failed".into(),
            ));
        }
        Ok(trailer)
    }
}

impl QobjHeader {
    /// Physical header length in bytes (`192 B` for `FLAG_EPOCH_KEK`, else `2048 B`).
    #[inline]
    pub const fn header_bytes(&self) -> usize {
        if self.is_epoch_kek() {
            QOBJ_COMPACT_HEADER_BYTES
        } else {
            QOBJ_HEADER_BYTES
        }
    }

    /// Physical stride in bytes of every full encrypted block (`block_size + 16`).
    #[inline]
    pub const fn physical_block_stride(&self) -> u64 {
        self.block_size as u64 + AEAD_TAG_BYTES as u64
    }

    /// Number of encrypted blocks stored in the body.
    #[inline]
    pub const fn total_blocks(&self) -> u64 {
        if self.padded_len == 0 {
            0
        } else {
            self.padded_len.div_ceil(self.block_size as u64)
        }
    }

    #[inline]
    pub const fn is_lz4_compressed(&self) -> bool {
        (self.flags & FLAG_COMPRESSED_LZ4) != 0
    }

    #[inline]
    pub const fn is_epoch_kek(&self) -> bool {
        (self.flags & FLAG_EPOCH_KEK) != 0
    }

    #[inline]
    pub const fn is_streaming_trailer(&self) -> bool {
        (self.flags & FLAG_STREAMING_TRAILER) != 0
    }

    #[inline]
    pub const fn is_tree_sha3(&self) -> bool {
        (self.flags & FLAG_TREE_SHA3) != 0
    }

    #[inline]
    pub const fn cipher_suite(&self) -> CipherSuite {
        if (self.flags & FLAG_CIPHER_AES256GCM) != 0 {
            CipherSuite::Aes256Gcm
        } else {
            CipherSuite::XChaCha20Poly1305
        }
    }

    /// Populate resolved lengths & digest from a verified [`QobjTrailer`] for streaming objects.
    pub fn apply_trailer(&mut self, trailer: &QobjTrailer) {
        self.plaintext_len = trailer.plaintext_len;
        self.stored_len = trailer.plaintext_len;
        self.padded_len = trailer.plaintext_len;
        self.plaintext_sha3_256 = trailer.plaintext_sha3_256;
    }

    /// Expected total physical size of the entire `QOBJ` object in bytes.
    pub fn total_physical_bytes(&self) -> u64 {
        let hdr_len = self.header_bytes() as u64;
        let trailer_len = if self.is_streaming_trailer() {
            QOBJ_TRAILER_BYTES as u64
        } else {
            0
        };
        if self.padded_len == 0 {
            return hdr_len + trailer_len;
        }
        let bs = self.block_size as u64;
        let full_blocks = self.padded_len / bs;
        let rem = self.padded_len % bs;
        let mut total = hdr_len + full_blocks * self.physical_block_stride();
        if rem > 0 {
            total += rem + AEAD_TAG_BYTES as u64;
        }
        total + trailer_len
    }

    /// Compute the exact physical byte range `[phys_start, phys_end)` and block index range
    /// `[first_block, last_block_inclusive]` needed to serve a logical byte range in **one** read.
    pub fn physical_range_for_logical(
        &self,
        logical_range: Range<u64>,
    ) -> Result<(Range<u64>, u64, u64)> {
        if self.is_lz4_compressed() {
            return Err(QobjError::InvalidInput(
                "direct physical byte-range translation requires uncompressed QOBJ blocks; use full open_bytes/stream for LZ4 objects".into(),
            ));
        }
        if logical_range.start > logical_range.end || logical_range.end > self.plaintext_len {
            return Err(QobjError::RangeOutOfBounds {
                start: logical_range.start,
                end: logical_range.end,
                len: self.plaintext_len,
            });
        }
        let hdr_len = self.header_bytes() as u64;
        if logical_range.start == logical_range.end {
            return Ok((hdr_len..hdr_len, 0, 0));
        }

        let bs = self.block_size as u64;
        let stride = self.physical_block_stride();
        let first_blk = logical_range.start / bs;
        let last_blk = (logical_range.end - 1) / bs;

        let phys_start = hdr_len + first_blk * stride;
        let last_blk_logical_len = self.block_logical_len(last_blk);
        let phys_end = hdr_len + last_blk * stride + last_blk_logical_len + AEAD_TAG_BYTES as u64;

        Ok((phys_start..phys_end, first_blk, last_blk))
    }

    /// Logical byte length of block `blk_idx` (before adding the 16-byte AEAD tag).
    #[inline]
    pub fn block_logical_len(&self, blk_idx: u64) -> u64 {
        let bs = self.block_size as u64;
        let start = blk_idx * bs;
        self.padded_len.saturating_sub(start).min(bs)
    }

    fn encode_common_fields(&self, buf: &mut [u8]) {
        buf[0..4].copy_from_slice(&QOBJ_MAGIC);
        buf[4..6].copy_from_slice(&self.version.to_le_bytes());
        buf[6..8].copy_from_slice(&self.flags.to_le_bytes());
        buf[8..12].copy_from_slice(&self.block_size.to_le_bytes());
        if self.is_streaming_trailer() {
            // Wire header for streaming objects commits zeros here; authoritative values live in QobjTrailer.
            buf[12..68].fill(0);
        } else {
            buf[12..20].copy_from_slice(&self.plaintext_len.to_le_bytes());
            buf[20..28].copy_from_slice(&self.stored_len.to_le_bytes());
            buf[28..36].copy_from_slice(&self.padded_len.to_le_bytes());
            buf[36..68].copy_from_slice(&self.plaintext_sha3_256);
        }
        buf[68..92].copy_from_slice(&self.nonce_seed);
        buf[92..124].copy_from_slice(&self.path_commit);
        buf[124..156].copy_from_slice(&self.key_epoch_id);
    }

    /// Serialize header prefix without trailing 32-byte MAC (`160 B` compact or `2016 B` full).
    fn encode_prefix_vec(&self) -> Vec<u8> {
        let prefix_len = self.header_bytes() - 32;
        let mut buf = vec![0u8; prefix_len];
        self.encode_common_fields(&mut buf);
        if !self.is_epoch_kek() {
            buf[156..156 + ML_KEM_1024_CT_BYTES].copy_from_slice(&self.ml_kem_1024_ct);
        }
        buf
    }

    /// Encode header bytes (`192 B` for `FLAG_EPOCH_KEK`, `2048 B` for full `ML-KEM-1024`).
    pub fn to_bytes_vec(&self) -> Vec<u8> {
        let total = self.header_bytes();
        let mut out = vec![0u8; total];
        let prefix = self.encode_prefix_vec();
        out[..total - 32].copy_from_slice(&prefix);
        out[total - 32..].copy_from_slice(&self.header_mac);
        out
    }

    /// Backward-compatible 2048-byte encoder for non-compact headers.
    pub fn to_bytes(&self) -> [u8; QOBJ_HEADER_BYTES] {
        let v = self.to_bytes_vec();
        let mut out = [0u8; QOBJ_HEADER_BYTES];
        out[..v.len().min(QOBJ_HEADER_BYTES)].copy_from_slice(&v[..v.len().min(QOBJ_HEADER_BYTES)]);
        out
    }

    /// Peek required header size from the first 8 bytes (`192` or `2048`).
    pub fn peek_header_bytes(prefix8: &[u8]) -> Result<usize> {
        if prefix8.len() < 8 {
            return Err(QobjError::InvalidFormat("QOBJ prefix < 8 bytes".into()));
        }
        if prefix8[0..4] != QOBJ_MAGIC {
            return Err(QobjError::InvalidFormat("invalid QOBJ magic bytes".into()));
        }
        let flags = u16::from_le_bytes(prefix8[6..8].try_into().unwrap());
        if (flags & FLAG_EPOCH_KEK) != 0 {
            Ok(QOBJ_COMPACT_HEADER_BYTES)
        } else {
            Ok(QOBJ_HEADER_BYTES)
        }
    }

    /// Parse a `QOBJ v1 / v2` header (`192 B` compact or `2048 B` full) without verifying its MAC yet.
    pub fn parse_unverified(bytes: &[u8]) -> Result<Self> {
        let needed = Self::peek_header_bytes(bytes)?;
        if bytes.len() < needed {
            return Err(QobjError::InvalidFormat(format!(
                "QOBJ header truncated: {} bytes < {needed}",
                bytes.len()
            )));
        }
        let version = u16::from_le_bytes(bytes[4..6].try_into().unwrap());
        if version != QOBJ_VERSION && version != QOBJ_VERSION_V2 {
            return Err(QobjError::UnsupportedVersion(version));
        }
        let flags = u16::from_le_bytes(bytes[6..8].try_into().unwrap());
        let block_size = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if !(4096..=4 * 1024 * 1024).contains(&block_size) {
            return Err(QobjError::InvalidFormat(format!(
                "invalid QOBJ block_size {block_size} (must be 4 KiB..=4 MiB)"
            )));
        }
        let plaintext_len = u64::from_le_bytes(bytes[12..20].try_into().unwrap());
        let stored_len = u64::from_le_bytes(bytes[20..28].try_into().unwrap());
        let padded_len = u64::from_le_bytes(bytes[28..36].try_into().unwrap());
        if padded_len < stored_len {
            return Err(QobjError::InvalidFormat(
                "QOBJ header padded_len < stored_len".into(),
            ));
        }
        let mut plaintext_sha3_256 = [0u8; 32];
        plaintext_sha3_256.copy_from_slice(&bytes[36..68]);
        let mut nonce_seed = [0u8; 24];
        nonce_seed.copy_from_slice(&bytes[68..92]);
        let mut path_commit = [0u8; 32];
        path_commit.copy_from_slice(&bytes[92..124]);
        let mut key_epoch_id = [0u8; 32];
        key_epoch_id.copy_from_slice(&bytes[124..156]);

        let mut ml_kem_1024_ct = [0u8; ML_KEM_1024_CT_BYTES];
        if (flags & FLAG_EPOCH_KEK) == 0 {
            ml_kem_1024_ct.copy_from_slice(&bytes[156..156 + ML_KEM_1024_CT_BYTES]);
        }
        let mut header_mac = [0u8; 32];
        header_mac.copy_from_slice(&bytes[needed - 32..needed]);

        let header = Self {
            version,
            flags,
            block_size,
            plaintext_len,
            stored_len,
            padded_len,
            plaintext_sha3_256,
            nonce_seed,
            path_commit,
            key_epoch_id,
            ml_kem_1024_ct,
            header_mac,
        };
        // The MAC is computed over the re-encoded prefix, so any wire byte the encoder does not
        // reproduce (reserved areas, streaming length fields) would otherwise go unauthenticated.
        if header.encode_prefix_vec().as_slice() != &bytes[..needed - 32] {
            return Err(QobjError::InvalidFormat(
                "non-canonical QOBJ header: reserved or unused bytes are not zero".into(),
            ));
        }
        Ok(header)
    }

    /// Decapsulate the per-object FDEK via `ML-KEM-1024` and verify `path_commit` + `KMAC256` MAC.
    pub fn verify_and_unlock(
        &self,
        recipient: &MlKem1024Keypair,
        expected_object_path: &str,
    ) -> Result<Zeroizing<[u8; 32]>> {
        if self.is_epoch_kek() {
            return Err(QobjError::Crypto(
                "QOBJ object uses FLAG_EPOCH_KEK; call verify_and_unlock_with_epoch()".into(),
            ));
        }
        let expected_commit = path_commitment(expected_object_path);
        if !ct_eq_32(&self.path_commit, &expected_commit) {
            return Err(QobjError::TamperDetected(format!(
                "QOBJ path_commit mismatch for '{expected_object_path}' (possible object substitution)"
            )));
        }
        let fdek = decapsulate_object_fdek(
            recipient,
            &self.key_epoch_id,
            &self.path_commit,
            &self.nonce_seed,
            &self.ml_kem_1024_ct,
        )?;
        let prefix = self.encode_prefix_vec();
        let expected_mac = compute_header_mac(&fdek, &prefix);
        if !ct_eq_32(&self.header_mac, &expected_mac) {
            return Err(QobjError::TamperDetected(
                "QOBJ header KMAC256 verification failed".into(),
            ));
        }
        Ok(fdek)
    }

    /// Fast-path (< 1 µs) unlock using an [`EpochKek`] for `FLAG_EPOCH_KEK` compact `QOBJ v2` objects.
    pub fn verify_and_unlock_with_epoch(
        &self,
        epoch_kek: &EpochKek,
        expected_object_path: &str,
    ) -> Result<Zeroizing<[u8; 32]>> {
        if !self.is_epoch_kek() {
            return Err(QobjError::Crypto(
                "QOBJ object does not use FLAG_EPOCH_KEK; call verify_and_unlock()".into(),
            ));
        }
        if !ct_eq_32(&self.key_epoch_id, &epoch_kek.key_epoch_id) {
            return Err(QobjError::TamperDetected(
                "QOBJ key_epoch_id does not match EpochKek".into(),
            ));
        }
        let expected_commit = path_commitment(expected_object_path);
        if !ct_eq_32(&self.path_commit, &expected_commit) {
            return Err(QobjError::TamperDetected(format!(
                "QOBJ path_commit mismatch for '{expected_object_path}'"
            )));
        }
        let fdek = epoch_kek.derive_object_fdek(&self.path_commit, &self.nonce_seed);
        let prefix = self.encode_prefix_vec();
        let expected_mac = compute_header_mac(&fdek, &prefix);
        if !ct_eq_32(&self.header_mac, &expected_mac) {
            return Err(QobjError::TamperDetected(
                "QOBJ v2 compact header KMAC256 verification failed".into(),
            ));
        }
        Ok(fdek)
    }
}

/// Compute bucket-rounded `padded_len` under `policy` without consuming a finite DP query budget.
pub fn compute_padded_len(stored_len: u64, block_size: u32, policy: BucketPolicy) -> u64 {
    if stored_len == 0 {
        return match policy {
            BucketPolicy::None => 0,
            BucketPolicy::CoarseTiers => block_size as u64,
            BucketPolicy::FixedMultiple(m) => m.max(block_size as u64),
        };
    }
    match policy {
        BucketPolicy::None => stored_len,
        BucketPolicy::CoarseTiers => {
            const TIERS: &[u64] = &[
                16 * 1024,
                64 * 1024,
                256 * 1024,
                1024 * 1024,
                4 * 1024 * 1024,
                16 * 1024 * 1024,
                64 * 1024 * 1024,
            ];
            for &tier in TIERS {
                if stored_len <= tier {
                    return tier;
                }
            }
            let step = 64 * 1024 * 1024;
            stored_len.div_ceil(step) * step
        }
        BucketPolicy::FixedMultiple(m) => {
            let mult = m.max(4096);
            stored_len.div_ceil(mult) * mult
        }
    }
}

/// Parallel FIPS 202 `SHA3-256` block-tree root over `plaintext` chunked by `block_size`.
pub fn compute_tree_sha3_256(plaintext: &[u8], block_size: usize) -> [u8; 32] {
    if plaintext.is_empty() {
        let mut root = Sha3_256::new();
        root.update(b"PQC_QOBJ_TREE_SHA3_V2");
        root.update(0u64.to_le_bytes());
        return root.finalize().into();
    }
    let chunks: Vec<&[u8]> = plaintext.chunks(block_size).collect();
    let leaves: Vec<[u8; 32]> = if chunks.len() as u64 >= PARALLEL_BLOCK_THRESHOLD {
        chunks
            .into_par_iter()
            .map(|c| Sha3_256::digest(c).into())
            .collect()
    } else {
        chunks
            .into_iter()
            .map(|c| Sha3_256::digest(c).into())
            .collect()
    };
    let mut root = Sha3_256::new();
    root.update(b"PQC_QOBJ_TREE_SHA3_V2");
    root.update((leaves.len() as u64).to_le_bytes());
    for leaf in &leaves {
        root.update(leaf);
    }
    root.finalize().into()
}

enum PayloadRef<'a> {
    Borrowed(&'a [u8]),
    Owned(Zeroizing<Vec<u8>>),
}

impl<'a> PayloadRef<'a> {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v.as_slice(),
        }
    }
}

fn seal_blocks_into_body(
    header: &QobjHeader,
    fdek: &[u8; 32],
    stored_payload: &[u8],
) -> Result<Vec<u8>> {
    let bs = header.block_size as usize;
    let total_blocks = header.total_blocks();
    let cipher_suite = header.cipher_suite();
    let stored_len = header.stored_len;
    let hdr_bytes = header.to_bytes_vec();
    let total_phys = header.total_physical_bytes() as usize;

    let mut out = vec![0u8; total_phys];
    out[..hdr_bytes.len()].copy_from_slice(&hdr_bytes);
    if total_blocks == 0 {
        return Ok(out);
    }

    let stride = bs + AEAD_TAG_BYTES;
    let body = &mut out[hdr_bytes.len()..];

    let encrypt_slot = |(blk_idx_usize, dst_slot): (usize, &mut [u8])| -> Result<()> {
        let blk_idx = blk_idx_usize as u64;
        let blk_start = blk_idx_usize * bs;
        let blk_logical_len = header.block_logical_len(blk_idx) as usize;
        let is_pad_block = blk_start as u64 >= stored_len;

        let mut pad_buf = Zeroizing::new(Vec::new());
        let block_pt: &[u8] =
            if !is_pad_block && blk_start + blk_logical_len <= stored_payload.len() {
                &stored_payload[blk_start..blk_start + blk_logical_len]
            } else {
                pad_buf.resize(blk_logical_len, 0u8);
                if blk_start < stored_payload.len() {
                    let avail = stored_payload.len() - blk_start;
                    let take = avail.min(blk_logical_len);
                    pad_buf[..take].copy_from_slice(&stored_payload[blk_start..blk_start + take]);
                }
                &pad_buf
            };

        let (blk_key, blk_nonce) = derive_block_key_and_nonce(fdek, &header.nonce_seed, blk_idx);
        let aad = build_block_aad(
            &header.path_commit,
            &header.key_epoch_id,
            blk_idx,
            header.stored_len,
            header.plaintext_len,
            header.flags,
            is_pad_block,
        );
        let ct = seal_block_with_cipher(cipher_suite, &blk_key, &blk_nonce, &aad, block_pt)?;
        dst_slot[..ct.len()].copy_from_slice(&ct);
        Ok(())
    };

    if total_blocks >= PARALLEL_BLOCK_THRESHOLD {
        body.par_chunks_mut(stride)
            .enumerate()
            .try_for_each(encrypt_slot)?;
    } else {
        body.chunks_mut(stride)
            .enumerate()
            .try_for_each(encrypt_slot)?;
    }

    Ok(out)
}

fn prepare_payload_and_flags<'a>(
    plaintext: &'a [u8],
    config: &QobjConfig,
    use_epoch_kek: bool,
) -> Result<(PayloadRef<'a>, [u8; 32], u16, u16, u64)> {
    config.validate()?;

    let (stored_payload, compressed_flag): (PayloadRef<'a>, bool) = match config.compression {
        CompressionMode::None => (PayloadRef::Borrowed(plaintext), false),
        CompressionMode::Lz4 => {
            let compressed = lz4_flex::block::compress_prepend_size(plaintext);
            if compressed.len() < plaintext.len() {
                (PayloadRef::Owned(Zeroizing::new(compressed)), true)
            } else {
                (PayloadRef::Borrowed(plaintext), false)
            }
        }
    };

    let stored_len = stored_payload.as_slice().len() as u64;
    let padded_len = compute_padded_len(stored_len, config.block_size, config.bucket_policy);

    let mut flags = config.extra_flags;
    if config.bucket_policy != BucketPolicy::None {
        flags |= FLAG_DP_BUCKET_PAD;
    }
    if compressed_flag {
        flags |= FLAG_COMPRESSED_LZ4;
    }
    if config.cipher_suite == CipherSuite::Aes256Gcm {
        flags |= FLAG_CIPHER_AES256GCM;
    }
    if use_epoch_kek {
        flags |= FLAG_EPOCH_KEK;
    }

    let is_v2 = use_epoch_kek || config.cipher_suite == CipherSuite::Aes256Gcm;
    let version = if is_v2 {
        flags |= FLAG_TREE_SHA3;
        QOBJ_VERSION_V2
    } else {
        QOBJ_VERSION
    };

    let plaintext_sha3_256: [u8; 32] = if is_v2 {
        compute_tree_sha3_256(plaintext, config.block_size as usize)
    } else {
        Sha3_256::digest(plaintext).into()
    };

    Ok((
        stored_payload,
        plaintext_sha3_256,
        version,
        flags,
        padded_len,
    ))
}

/// Seal a byte slice into a complete `QOBJ v1 / v2` container (parallelized via `rayon` for `>= 4` blocks).
pub fn seal_bytes(
    recipient_pk: &KemPublicKey,
    object_path: &str,
    plaintext: &[u8],
    config: &QobjConfig,
) -> Result<(QobjHeader, Vec<u8>)> {
    let (stored_payload, plaintext_sha3_256, version, flags, padded_len) =
        prepare_payload_and_flags(plaintext, config, false)?;

    let path_commit = path_commitment(object_path);
    let nonce_seed = random_bytes::<24>();
    let (ml_kem_1024_ct, fdek) = encapsulate_object_fdek(
        recipient_pk,
        &config.key_epoch_id,
        &path_commit,
        &nonce_seed,
    )?;

    let mut header = QobjHeader {
        version,
        flags,
        block_size: config.block_size,
        plaintext_len: plaintext.len() as u64,
        stored_len: stored_payload.as_slice().len() as u64,
        padded_len,
        plaintext_sha3_256,
        nonce_seed,
        path_commit,
        key_epoch_id: config.key_epoch_id,
        ml_kem_1024_ct,
        header_mac: [0u8; 32],
    };
    let prefix = header.encode_prefix_vec();
    header.header_mac = compute_header_mac(&fdek, &prefix);

    let out = seal_blocks_into_body(&header, &fdek, stored_payload.as_slice())?;
    Ok((header, out))
}

/// High-IOPS `QOBJ v2` seal using an [`EpochKek`] (`192 B` compact header, < 1 µs KDF, parallel blocks).
pub fn seal_bytes_with_epoch(
    epoch_kek: &EpochKek,
    object_path: &str,
    plaintext: &[u8],
    config: &QobjConfig,
) -> Result<(QobjHeader, Vec<u8>)> {
    let (stored_payload, plaintext_sha3_256, version, flags, padded_len) =
        prepare_payload_and_flags(plaintext, config, true)?;

    let path_commit = path_commitment(object_path);
    let nonce_seed = random_bytes::<24>();
    let fdek = epoch_kek.derive_object_fdek(&path_commit, &nonce_seed);

    let mut header = QobjHeader {
        version,
        flags,
        block_size: config.block_size,
        plaintext_len: plaintext.len() as u64,
        stored_len: stored_payload.as_slice().len() as u64,
        padded_len,
        plaintext_sha3_256,
        nonce_seed,
        path_commit,
        key_epoch_id: epoch_kek.key_epoch_id,
        ml_kem_1024_ct: [0u8; ML_KEM_1024_CT_BYTES],
        header_mac: [0u8; 32],
    };
    let prefix = header.encode_prefix_vec();
    header.header_mac = compute_header_mac(&fdek, &prefix);

    let out = seal_blocks_into_body(&header, &fdek, stored_payload.as_slice())?;
    Ok((header, out))
}

/// True $O(\text{BlockSize})$ streaming multipart writer (`QOBJ v2` + `FLAG_STREAMING_TRAILER`).
///
/// Encrypts every full `block_size` chunk immediately (in parallel via `rayon` when a part spans
/// `>= 4` blocks) without buffering the full object in RAM. Finalizes with an authenticated
/// 96-byte [`QobjTrailer`].
pub struct QobjStreamWriter {
    header: QobjHeader,
    fdek: Zeroizing<[u8; 32]>,
    pending: Zeroizing<Vec<u8>>,
    next_block_index: u64,
    total_plaintext_len: u64,
    hasher: Sha3_256,
    header_emitted: bool,
}

impl QobjStreamWriter {
    /// Start a streaming `QOBJ v2` upload with per-object `ML-KEM-1024` encapsulation.
    pub fn new_with_pk(
        recipient_pk: &KemPublicKey,
        object_path: &str,
        config: &QobjConfig,
    ) -> Result<Self> {
        config.validate()?;
        let mut flags = config.extra_flags | FLAG_STREAMING_TRAILER;
        if config.cipher_suite == CipherSuite::Aes256Gcm {
            flags |= FLAG_CIPHER_AES256GCM;
        }
        let path_commit = path_commitment(object_path);
        let nonce_seed = random_bytes::<24>();
        let (ml_kem_1024_ct, fdek) = encapsulate_object_fdek(
            recipient_pk,
            &config.key_epoch_id,
            &path_commit,
            &nonce_seed,
        )?;

        let mut header = QobjHeader {
            version: QOBJ_VERSION_V2,
            flags,
            block_size: config.block_size,
            plaintext_len: 0,
            stored_len: 0,
            padded_len: 0,
            plaintext_sha3_256: [0u8; 32],
            nonce_seed,
            path_commit,
            key_epoch_id: config.key_epoch_id,
            ml_kem_1024_ct,
            header_mac: [0u8; 32],
        };
        let prefix = header.encode_prefix_vec();
        header.header_mac = compute_header_mac(&fdek, &prefix);

        Ok(Self {
            header,
            fdek,
            pending: Zeroizing::new(Vec::with_capacity(config.block_size as usize)),
            next_block_index: 0,
            total_plaintext_len: 0,
            hasher: Sha3_256::new(),
            header_emitted: false,
        })
    }

    /// Start a high-IOPS streaming `QOBJ v2` upload with compact `192 B` `EpochKek` header.
    pub fn new_with_epoch(
        epoch_kek: &EpochKek,
        object_path: &str,
        config: &QobjConfig,
    ) -> Result<Self> {
        config.validate()?;
        let mut flags = config.extra_flags | FLAG_STREAMING_TRAILER | FLAG_EPOCH_KEK;
        if config.cipher_suite == CipherSuite::Aes256Gcm {
            flags |= FLAG_CIPHER_AES256GCM;
        }
        let path_commit = path_commitment(object_path);
        let nonce_seed = random_bytes::<24>();
        let fdek = epoch_kek.derive_object_fdek(&path_commit, &nonce_seed);

        let mut header = QobjHeader {
            version: QOBJ_VERSION_V2,
            flags,
            block_size: config.block_size,
            plaintext_len: 0,
            stored_len: 0,
            padded_len: 0,
            plaintext_sha3_256: [0u8; 32],
            nonce_seed,
            path_commit,
            key_epoch_id: epoch_kek.key_epoch_id,
            ml_kem_1024_ct: [0u8; ML_KEM_1024_CT_BYTES],
            header_mac: [0u8; 32],
        };
        let prefix = header.encode_prefix_vec();
        header.header_mac = compute_header_mac(&fdek, &prefix);

        Ok(Self {
            header,
            fdek,
            pending: Zeroizing::new(Vec::with_capacity(config.block_size as usize)),
            next_block_index: 0,
            total_plaintext_len: 0,
            hasher: Sha3_256::new(),
            header_emitted: false,
        })
    }

    /// Feed an arbitrary plaintext slice and immediately return encrypted wire bytes ready to flush.
    pub fn write_chunk(&mut self, data: &[u8]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        if !self.header_emitted {
            out.extend_from_slice(&self.header.to_bytes_vec());
            self.header_emitted = true;
        }
        if data.is_empty() {
            return Ok(out);
        }

        self.hasher.update(data);
        self.total_plaintext_len += data.len() as u64;

        let bs = self.header.block_size as usize;
        let mut full_blocks: Vec<Vec<u8>> = Vec::new();

        let mut offset = 0usize;
        if !self.pending.is_empty() {
            let need = bs - self.pending.len();
            let take = need.min(data.len());
            self.pending.extend_from_slice(&data[..take]);
            offset += take;
            if self.pending.len() == bs {
                full_blocks.push(std::mem::take(&mut *self.pending));
            }
        }
        while offset + bs <= data.len() {
            full_blocks.push(data[offset..offset + bs].to_vec());
            offset += bs;
        }
        if offset < data.len() {
            self.pending.extend_from_slice(&data[offset..]);
        }

        if !full_blocks.is_empty() {
            let base_idx = self.next_block_index;
            self.next_block_index += full_blocks.len() as u64;
            let cipher_suite = self.header.cipher_suite();
            let fdek = &self.fdek;
            let header = &self.header;

            let encrypt_block = |(i, pt): (usize, Vec<u8>)| -> Result<Vec<u8>> {
                let blk_idx = base_idx + i as u64;
                let (blk_key, blk_nonce) =
                    derive_block_key_and_nonce(fdek, &header.nonce_seed, blk_idx);
                let aad = build_block_aad(
                    &header.path_commit,
                    &header.key_epoch_id,
                    blk_idx,
                    0,
                    0,
                    header.flags,
                    false,
                );
                seal_block_with_cipher(cipher_suite, &blk_key, &blk_nonce, &aad, &pt)
            };

            let cts: Vec<Vec<u8>> = if full_blocks.len() as u64 >= PARALLEL_BLOCK_THRESHOLD {
                full_blocks
                    .into_par_iter()
                    .enumerate()
                    .map(encrypt_block)
                    .collect::<Result<Vec<_>>>()?
            } else {
                full_blocks
                    .into_iter()
                    .enumerate()
                    .map(encrypt_block)
                    .collect::<Result<Vec<_>>>()?
            };

            out.reserve(cts.iter().map(Vec::len).sum());
            for ct in cts {
                out.extend_from_slice(&ct);
            }
        }

        Ok(out)
    }

    /// Flush any remaining partial block and emit the authenticated 96-byte [`QobjTrailer`].
    pub fn finish(mut self) -> Result<(QobjHeader, Vec<u8>)> {
        let mut out = Vec::new();
        if !self.header_emitted {
            out.extend_from_slice(&self.header.to_bytes_vec());
            self.header_emitted = true;
        }
        if !self.pending.is_empty() {
            let blk_idx = self.next_block_index;
            self.next_block_index += 1;
            let (blk_key, blk_nonce) =
                derive_block_key_and_nonce(&self.fdek, &self.header.nonce_seed, blk_idx);
            let aad = build_block_aad(
                &self.header.path_commit,
                &self.header.key_epoch_id,
                blk_idx,
                0,
                0,
                self.header.flags,
                false,
            );
            let ct = seal_block_with_cipher(
                self.header.cipher_suite(),
                &blk_key,
                &blk_nonce,
                &aad,
                &self.pending,
            )?;
            out.extend_from_slice(&ct);
        }

        let plaintext_sha3_256: [u8; 32] = self.hasher.finalize().into();
        let mut trailer = QobjTrailer {
            plaintext_len: self.total_plaintext_len,
            total_blocks: self.next_block_index,
            plaintext_sha3_256,
            trailer_mac: [0u8; 32],
        };
        trailer.trailer_mac = compute_trailer_mac(&self.fdek, &trailer.encode_prefix());
        out.extend_from_slice(&trailer.to_bytes());

        self.header.apply_trailer(&trailer);
        Ok((self.header, out))
    }
}

/// Stream-seal a reader of known `plaintext_len` directly to a seekable writer in $O(\text{BlockSize})$ RAM.
pub fn seal_stream_seekable<R: Read, W: Write + std::io::Seek>(
    recipient_pk: &KemPublicKey,
    object_path: &str,
    mut reader: R,
    plaintext_len: u64,
    mut writer: W,
    config: &QobjConfig,
) -> Result<QobjHeader> {
    config.validate()?;
    if config.compression != CompressionMode::None {
        return Err(QobjError::InvalidInput(
            "seal_stream_seekable requires CompressionMode::None for O(BlockSize) streaming".into(),
        ));
    }

    let padded_len = compute_padded_len(plaintext_len, config.block_size, config.bucket_policy);
    let mut flags = config.extra_flags;
    if config.bucket_policy != BucketPolicy::None {
        flags |= FLAG_DP_BUCKET_PAD;
    }
    if config.cipher_suite == CipherSuite::Aes256Gcm {
        flags |= FLAG_CIPHER_AES256GCM;
    }
    let version = if config.cipher_suite == CipherSuite::Aes256Gcm {
        QOBJ_VERSION_V2
    } else {
        QOBJ_VERSION
    };

    let path_commit = path_commitment(object_path);
    let nonce_seed = random_bytes::<24>();
    let (ml_kem_1024_ct, fdek) = encapsulate_object_fdek(
        recipient_pk,
        &config.key_epoch_id,
        &path_commit,
        &nonce_seed,
    )?;

    let start_pos = writer.stream_position()?;
    writer.write_all(&[0u8; QOBJ_HEADER_BYTES])?;

    let bs = config.block_size as usize;
    let total_blocks = if padded_len == 0 {
        0
    } else {
        padded_len.div_ceil(bs as u64)
    };

    let mut hasher = Sha3_256::new();
    let mut buf = Zeroizing::new(vec![0u8; bs]);
    let mut remaining_pt = plaintext_len;

    for blk_idx in 0..total_blocks {
        let blk_logical_len = padded_len
            .saturating_sub(blk_idx * bs as u64)
            .min(bs as u64) as usize;
        let is_pad_block = remaining_pt == 0;

        buf[..blk_logical_len].fill(0);
        if remaining_pt > 0 {
            let to_read = (remaining_pt as usize).min(blk_logical_len);
            reader.read_exact(&mut buf[..to_read])?;
            hasher.update(&buf[..to_read]);
            remaining_pt -= to_read as u64;
        }

        let (blk_key, blk_nonce) = derive_block_key_and_nonce(&fdek, &nonce_seed, blk_idx);
        let aad = build_block_aad(
            &path_commit,
            &config.key_epoch_id,
            blk_idx,
            plaintext_len,
            plaintext_len,
            flags,
            is_pad_block,
        );
        let ct = seal_block_with_cipher(
            config.cipher_suite,
            &blk_key,
            &blk_nonce,
            &aad,
            &buf[..blk_logical_len],
        )?;
        writer.write_all(&ct)?;
    }

    let plaintext_sha3_256: [u8; 32] = hasher.finalize().into();
    let mut header = QobjHeader {
        version,
        flags,
        block_size: config.block_size,
        plaintext_len,
        stored_len: plaintext_len,
        padded_len,
        plaintext_sha3_256,
        nonce_seed,
        path_commit,
        key_epoch_id: config.key_epoch_id,
        ml_kem_1024_ct,
        header_mac: [0u8; 32],
    };
    let prefix = header.encode_prefix_vec();
    header.header_mac = compute_header_mac(&fdek, &prefix);

    let end_pos = writer.stream_position()?;
    writer.seek(std::io::SeekFrom::Start(start_pos))?;
    writer.write_all(&header.to_bytes_vec())?;
    writer.seek(std::io::SeekFrom::Start(end_pos))?;
    writer.flush()?;

    Ok(header)
}

/// Decrypt an exact logical byte range from a pre-fetched physical slice covering
/// `[first_block..=last_block]` (parallelized via `rayon` for `>= 4` blocks).
pub fn decrypt_physical_blocks_for_range(
    header: &QobjHeader,
    fdek: &[u8; 32],
    logical_range: Range<u64>,
    first_block: u64,
    last_block: u64,
    physical_slice: &[u8],
) -> Result<Zeroizing<Vec<u8>>> {
    if logical_range.start == logical_range.end {
        return Ok(Zeroizing::new(Vec::new()));
    }

    let bs = header.block_size as u64;
    let cipher_suite = header.cipher_suite();
    let streaming = header.is_streaming_trailer();
    let aad_stored = if streaming { 0 } else { header.stored_len };
    let aad_plain = if streaming { 0 } else { header.plaintext_len };

    // Pre-compute byte spans for each block in `physical_slice`
    let mut spans = Vec::with_capacity((last_block - first_block + 1) as usize);
    let mut cursor = 0usize;
    for blk_idx in first_block..=last_block {
        let blk_logical_len = header.block_logical_len(blk_idx) as usize;
        let blk_phys_len = blk_logical_len + AEAD_TAG_BYTES;
        if cursor + blk_phys_len > physical_slice.len() {
            return Err(QobjError::InvalidFormat(format!(
                "physical range slice truncated at block {blk_idx}: need {} bytes, have {}",
                cursor + blk_phys_len,
                physical_slice.len()
            )));
        }
        spans.push((blk_idx, blk_logical_len, cursor, cursor + blk_phys_len));
        cursor += blk_phys_len;
    }

    let decrypt_one =
        |(blk_idx, blk_logical_len, start, end): (u64, usize, usize, usize)| -> Result<Vec<u8>> {
            let is_pad_block = !streaming && blk_idx * bs >= header.stored_len;
            let (blk_key, blk_nonce) =
                derive_block_key_and_nonce(fdek, &header.nonce_seed, blk_idx);
            let aad = build_block_aad(
                &header.path_commit,
                &header.key_epoch_id,
                blk_idx,
                aad_stored,
                aad_plain,
                header.flags,
                is_pad_block,
            );
            let pt = open_block_with_cipher(
                cipher_suite,
                &blk_key,
                &blk_nonce,
                &aad,
                &physical_slice[start..end],
            )?;
            let blk_global_start = blk_idx * bs;
            let slice_start = logical_range.start.saturating_sub(blk_global_start) as usize;
            let slice_end =
                (logical_range.end - blk_global_start).min(blk_logical_len as u64) as usize;
            Ok(pt[slice_start..slice_end].to_vec())
        };

    let pieces: Vec<Vec<u8>> = if spans.len() as u64 >= PARALLEL_BLOCK_THRESHOLD {
        spans
            .into_par_iter()
            .map(decrypt_one)
            .collect::<Result<Vec<_>>>()?
    } else {
        spans
            .into_iter()
            .map(decrypt_one)
            .collect::<Result<Vec<_>>>()?
    };

    let out_len = (logical_range.end - logical_range.start) as usize;
    let mut out = Zeroizing::new(Vec::with_capacity(out_len));
    for p in pieces {
        out.extend_from_slice(&p);
    }
    Ok(out)
}

/// Decrypt, verify, and (if LZ4-compressed) decompress a complete `QOBJ v1 / v2` container in memory.
pub fn open_bytes(
    recipient: &MlKem1024Keypair,
    object_path: &str,
    qobj_bytes: &[u8],
) -> Result<(QobjHeader, Zeroizing<Vec<u8>>)> {
    let mut header = QobjHeader::parse_unverified(qobj_bytes)?;
    let fdek = header.verify_and_unlock(recipient, object_path)?;
    let pt = open_bytes_with_fdek(&mut header, &fdek, qobj_bytes)?;
    Ok((header, pt))
}

/// High-IOPS `QOBJ v2` open using an [`EpochKek`].
pub fn open_bytes_with_epoch(
    epoch_kek: &EpochKek,
    object_path: &str,
    qobj_bytes: &[u8],
) -> Result<(QobjHeader, Zeroizing<Vec<u8>>)> {
    let mut header = QobjHeader::parse_unverified(qobj_bytes)?;
    let fdek = header.verify_and_unlock_with_epoch(epoch_kek, object_path)?;
    let pt = open_bytes_with_fdek(&mut header, &fdek, qobj_bytes)?;
    Ok((header, pt))
}

/// Decrypt and verify a complete `QOBJ v1 / v2` container using an already-unlocked `(header, fdek)`.
pub fn open_bytes_with_fdek(
    header: &mut QobjHeader,
    fdek: &[u8; 32],
    qobj_bytes: &[u8],
) -> Result<Zeroizing<Vec<u8>>> {
    if header.is_streaming_trailer() {
        let hdr_len = header.header_bytes();
        if qobj_bytes.len() < hdr_len + QOBJ_TRAILER_BYTES {
            return Err(QobjError::TamperDetected(
                "streaming QOBJ truncated before trailer".into(),
            ));
        }
        let trailer_start = qobj_bytes.len() - QOBJ_TRAILER_BYTES;
        let trailer = QobjTrailer::parse_and_verify(&qobj_bytes[trailer_start..], fdek)?;
        header.apply_trailer(&trailer);
    }

    let expected_phys = header.total_physical_bytes() as usize;
    if qobj_bytes.len() != expected_phys {
        return Err(QobjError::TamperDetected(format!(
            "QOBJ physical size {} != header-authenticated expected size {}",
            qobj_bytes.len(),
            expected_phys
        )));
    }

    let bs = header.block_size as u64;
    let total_blocks = header.total_blocks();
    let cipher_suite = header.cipher_suite();
    let streaming = header.is_streaming_trailer();
    let aad_stored = if streaming { 0 } else { header.stored_len };
    let aad_plain = if streaming { 0 } else { header.plaintext_len };

    let mut spans = Vec::with_capacity(total_blocks as usize);
    let mut cursor = header.header_bytes();
    for blk_idx in 0..total_blocks {
        let blk_logical_len = header.block_logical_len(blk_idx) as usize;
        let blk_phys_len = blk_logical_len + AEAD_TAG_BYTES;
        spans.push((blk_idx, cursor, cursor + blk_phys_len));
        cursor += blk_phys_len;
    }

    let decrypt_one = |(blk_idx, start, end): (u64, usize, usize)| -> Result<Zeroizing<Vec<u8>>> {
        let is_pad_block = !streaming && blk_idx * bs >= header.stored_len;
        let (blk_key, blk_nonce) = derive_block_key_and_nonce(fdek, &header.nonce_seed, blk_idx);
        let aad = build_block_aad(
            &header.path_commit,
            &header.key_epoch_id,
            blk_idx,
            aad_stored,
            aad_plain,
            header.flags,
            is_pad_block,
        );
        open_block_with_cipher(
            cipher_suite,
            &blk_key,
            &blk_nonce,
            &aad,
            &qobj_bytes[start..end],
        )
    };

    let decrypted_blocks: Vec<Zeroizing<Vec<u8>>> = if total_blocks >= PARALLEL_BLOCK_THRESHOLD {
        spans
            .into_par_iter()
            .map(decrypt_one)
            .collect::<Result<Vec<_>>>()?
    } else {
        spans
            .into_iter()
            .map(decrypt_one)
            .collect::<Result<Vec<_>>>()?
    };

    let mut stored = Zeroizing::new(Vec::with_capacity(header.stored_len as usize));
    for pt in decrypted_blocks {
        let remaining = (header.stored_len as usize).saturating_sub(stored.len());
        if remaining > 0 {
            let take = remaining.min(pt.len());
            stored.extend_from_slice(&pt[..take]);
        }
    }

    let plaintext = if header.is_lz4_compressed() {
        let decompressed = lz4_flex::block::decompress_size_prepended(&stored)
            .map_err(|e| QobjError::InvalidFormat(format!("LZ4 decompression failed: {e}")))?;
        Zeroizing::new(decompressed)
    } else {
        stored
    };

    if plaintext.len() as u64 != header.plaintext_len {
        return Err(QobjError::TamperDetected(format!(
            "QOBJ plaintext len {} != header plaintext_len {}",
            plaintext.len(),
            header.plaintext_len
        )));
    }

    let actual_sha: [u8; 32] = if header.is_tree_sha3() {
        compute_tree_sha3_256(&plaintext, header.block_size as usize)
    } else {
        Sha3_256::digest(&*plaintext).into()
    };
    if !ct_eq_32(&actual_sha, &header.plaintext_sha3_256) {
        return Err(QobjError::TamperDetected(
            "QOBJ whole-object SHA3-256 verification failed".into(),
        ));
    }

    Ok(plaintext)
}

/// Stream-decrypt an uncompressed `QOBJ v1 / v2` container directly to `writer` in $O(\text{BlockSize})$ RAM.
pub fn open_stream<R: Read, W: Write>(
    recipient: &MlKem1024Keypair,
    object_path: &str,
    mut reader: R,
    mut writer: W,
) -> Result<QobjHeader> {
    let mut hdr_buf = [0u8; QOBJ_HEADER_BYTES];
    reader.read_exact(&mut hdr_buf)?;
    let header = QobjHeader::parse_unverified(&hdr_buf)?;
    if header.is_lz4_compressed() || header.is_streaming_trailer() {
        return Err(QobjError::InvalidInput(
            "open_stream requires known-length uncompressed QOBJ; use open_bytes for LZ4 or streaming-trailer objects".into(),
        ));
    }
    let fdek = header.verify_and_unlock(recipient, object_path)?;
    let cipher_suite = header.cipher_suite();
    let bs = header.block_size as u64;
    let total_blocks = header.total_blocks();
    let mut hasher = Sha3_256::new();
    let mut remaining_pt = header.plaintext_len;
    let mut ct_buf = vec![0u8; header.block_size as usize + AEAD_TAG_BYTES];

    for blk_idx in 0..total_blocks {
        let blk_logical_len = header.block_logical_len(blk_idx) as usize;
        let blk_phys_len = blk_logical_len + AEAD_TAG_BYTES;
        let is_pad_block = blk_idx * bs >= header.stored_len;
        reader.read_exact(&mut ct_buf[..blk_phys_len])?;

        let (blk_key, blk_nonce) = derive_block_key_and_nonce(&fdek, &header.nonce_seed, blk_idx);
        let aad = build_block_aad(
            &header.path_commit,
            &header.key_epoch_id,
            blk_idx,
            header.stored_len,
            header.plaintext_len,
            header.flags,
            is_pad_block,
        );
        let pt = open_block_with_cipher(
            cipher_suite,
            &blk_key,
            &blk_nonce,
            &aad,
            &ct_buf[..blk_phys_len],
        )?;
        if remaining_pt > 0 {
            let take = (remaining_pt as usize).min(pt.len());
            hasher.update(&pt[..take]);
            writer.write_all(&pt[..take])?;
            remaining_pt -= take as u64;
        }
    }

    writer.flush()?;
    let actual_sha: [u8; 32] = hasher.finalize().into();
    if !ct_eq_32(&actual_sha, &header.plaintext_sha3_256) {
        return Err(QobjError::TamperDetected(
            "QOBJ stream SHA3-256 verification failed".into(),
        ));
    }
    Ok(header)
}
