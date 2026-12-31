//! Pure Post-Quantum cryptographic primitives for `QOBJ v1` and `QOBJ v2`.
//!
//! Strictly zero classical asymmetric cryptography (`#![forbid(unsafe_code)]`):
//! - Key Encapsulation: FIPS 203 `ML-KEM-1024` (Level 5, 1,568-byte ciphertext)
//! - KDF & MAC: NIST SP 800-185 `KMAC256` & NIST SP 800-227 `kmac256_kem_kdf` (`pqc-certs`)
//! - Symmetric AEAD:
//!   - `XChaCha20-Poly1305` (256-bit key, 192-bit derived nonce) — portable software speed
//!   - `AES-256-GCM` (256-bit key = 128-bit Grover PQ security, 96-bit derived nonce) — hardware AES-NI / ARMv8 Crypto CE
//! - Hashing: FIPS 202 `SHA3-256` / `SHA3-512`

use aes_gcm::{Aes256Gcm, Nonce as AesNonce};
use chacha20poly1305::{
    XChaCha20Poly1305,
    aead::{Aead, KeyInit, Payload},
};
use pqc_certs::profile::{KemKdfRole, Transcript, kmac256, kmac256_32, kmac256_kem_kdf};
use pqc_kem::{
    fips203::MlKem1024Keypair,
    types::{KemAlgorithm, KemCiphertext, KemPublicKey},
};
use rand::{RngCore, rngs::OsRng};
use serde::{Deserialize, Serialize};
use sha3::{Digest, Sha3_256, Sha3_512};
use subtle::ConstantTimeEq;
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::{QobjError, Result};

/// Exact FIPS 203 `ML-KEM-1024` ciphertext size in bytes.
pub const ML_KEM_1024_CT_BYTES: usize = 1568;

/// AEAD authentication tag length appended to every encrypted block (Poly1305 / GHASH = 16 B).
pub const AEAD_TAG_BYTES: usize = 16;

/// Symmetric 256-bit AEAD cipher suite (both provide 128-bit post-quantum Grover security).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CipherSuite {
    /// Portable pure-Rust `XChaCha20-Poly1305` (256-bit key, 192-bit derived nonce).
    #[default]
    XChaCha20Poly1305,
    /// Hardware-accelerated `AES-256-GCM` (AES-NI / ARMv8 Crypto CE, 256-bit key, 96-bit derived nonce).
    Aes256Gcm,
}

/// Nonce length (`96 bits`) for `AES-256-GCM` `EpochKek` key wrapping.
pub const EPOCH_KEK_WRAP_NONCE_BYTES: usize = 12;

/// Exact byte length (`32 B` key + `16 B` GHASH tag = `48 B`) of an `AES-256-GCM` wrapped `EpochKek`.
pub const WRAPPED_EPOCH_KEK_BYTES: usize = 32 + AEAD_TAG_BYTES;

/// A single recipient's `ML-KEM-1024` + NIST SP 800-227 `KMAC256` + `AES-256-GCM` wrapped
/// 256-bit [`EpochKek`] envelope (zero classical asymmetric cryptography).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WrappedEpochKek {
    /// Identifier of the shared key epoch this wrapped KEK unlocks.
    pub key_epoch_id: [u8; 32],
    /// Application/policy recipient identifier (e.g., DID or tenant slot), bound into KDF & AAD.
    pub recipient_id: String,
    /// Raw FIPS 203 `ML-KEM-1024` ciphertext (`1,568` bytes).
    pub kem_ciphertext: Vec<u8>,
    /// `96-bit` random `AES-256-GCM` nonce (`12` bytes).
    pub wrap_nonce: [u8; EPOCH_KEK_WRAP_NONCE_BYTES],
    /// `AES-256-GCM` wrapped 32-byte `EpochKek` + 16-byte GHASH tag (`48` bytes).
    pub wrapped_kek: Vec<u8>,
}

fn build_epoch_kek_wrap_transcript(
    key_epoch_id: &[u8; 32],
    recipient_id: &str,
    aad: &[u8],
) -> Transcript {
    let mut transcript = Transcript::new(b"PQC_QOBJ_EPOCH_KEK_WRAP_V1");
    transcript.append_bytes(b"key_epoch_id", key_epoch_id);
    transcript.append_bytes(b"recipient_id", recipient_id.as_bytes());
    transcript.append_bytes(b"aad", aad);
    transcript
}

/// Session- or epoch-scoped 256-bit Key Encryption Key (KEK) established once via FIPS 203
/// `ML-KEM-1024` and reused to derive per-object FDEKs via `KMAC256` in < 1 µs (`QOBJ v2` fast-path).
#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct EpochKek {
    pub key_epoch_id: [u8; 32],
    kek: [u8; 32],
    /// The `ML-KEM-1024` ciphertext that established this epoch KEK (for distribution/audit).
    pub ml_kem_1024_ct: [u8; ML_KEM_1024_CT_BYTES],
}

impl EpochKek {
    /// Generate a fresh random 256-bit shared `EpochKek` from `OsRng` for zero-copy
    /// multi-recipient distribution via [`Self::wrap_for_recipient`] / [`Self::wrap_for_recipients`].
    pub fn generate_shared(key_epoch_id: [u8; 32]) -> Self {
        let raw = Zeroizing::new(random_bytes::<32>());
        Self::from_raw_kek(key_epoch_id, *raw)
    }

    /// Borrow a zeroizing copy of the raw 32-byte epoch KEK material.
    pub fn raw_kek_bytes(&self) -> Zeroizing<[u8; 32]> {
        Zeroizing::new(self.kek)
    }

    /// Establish a fresh 256-bit `EpochKek` encapsulated under `recipient_pk` (`ML-KEM-1024`).
    pub fn encapsulate(recipient_pk: &KemPublicKey, key_epoch_id: [u8; 32]) -> Result<Self> {
        if recipient_pk.algorithm != KemAlgorithm::MlKem1024 {
            return Err(QobjError::Crypto(format!(
                "EpochKek requires FIPS 203 ML-KEM-1024, got {:?}",
                recipient_pk.algorithm
            )));
        }
        let (ct, ss) = MlKem1024Keypair::encapsulate(&mut OsRng, recipient_pk)
            .map_err(|e| QobjError::Crypto(format!("ML-KEM-1024 epoch encapsulate: {e}")))?;
        let ct_arr: [u8; ML_KEM_1024_CT_BYTES] = ct.bytes.as_slice().try_into().map_err(|_| {
            QobjError::Crypto(format!(
                "unexpected ML-KEM-1024 ciphertext length {}",
                ct.bytes.len()
            ))
        })?;
        let mut transcript = Transcript::new(b"PQC_QOBJ_EPOCH_KEK_V2");
        transcript.append_bytes(b"key_epoch_id", &key_epoch_id);
        let kek = kmac256_kem_kdf(
            ss.as_bytes(),
            KemAlgorithm::MlKem1024.as_str(),
            &recipient_pk.bytes,
            &ct_arr,
            KemKdfRole::Initiator,
            transcript.as_bytes(),
            b"PQC_QOBJ_EPOCH_KEK_KEY_V2",
        );
        Ok(Self {
            key_epoch_id,
            kek: *kek,
            ml_kem_1024_ct: ct_arr,
        })
    }

    /// Decapsulate an `EpochKek` from its `ML-KEM-1024` ciphertext using `recipient`.
    pub fn decapsulate(
        recipient: &MlKem1024Keypair,
        key_epoch_id: [u8; 32],
        ml_kem_1024_ct: [u8; ML_KEM_1024_CT_BYTES],
    ) -> Result<Self> {
        let ct = KemCiphertext::new(KemAlgorithm::MlKem1024, ml_kem_1024_ct.to_vec());
        let ss = recipient
            .decapsulate(&ct)
            .map_err(|e| QobjError::Crypto(format!("ML-KEM-1024 epoch decapsulate: {e}")))?;
        let pk = recipient.public_key();
        let mut transcript = Transcript::new(b"PQC_QOBJ_EPOCH_KEK_V2");
        transcript.append_bytes(b"key_epoch_id", &key_epoch_id);
        let kek = kmac256_kem_kdf(
            ss.as_bytes(),
            KemAlgorithm::MlKem1024.as_str(),
            &pk.bytes,
            &ml_kem_1024_ct,
            KemKdfRole::Initiator,
            transcript.as_bytes(),
            b"PQC_QOBJ_EPOCH_KEK_KEY_V2",
        );
        Ok(Self {
            key_epoch_id,
            kek: *kek,
            ml_kem_1024_ct,
        })
    }

    /// Rebuild an [`EpochKek`] from a folder KEK that was wrapped to one or more recipients.
    ///
    /// [`Self::encapsulate`] derives the KEK from a single recipient ML-KEM transcript, so that
    /// epoch cannot be shared by re-encapsulating it. Folder tools generate a random KEK, wrap
    /// those 32 bytes to each recipient, and reconstruct the epoch with this constructor.
    /// Compact `QOBJ v2` headers do not store the epoch ciphertext, so a zero ciphertext is kept.
    pub fn from_raw_kek(key_epoch_id: [u8; 32], kek: [u8; 32]) -> Self {
        Self {
            key_epoch_id,
            kek,
            ml_kem_1024_ct: [0u8; ML_KEM_1024_CT_BYTES],
        }
    }

    /// Wrap this 256-bit `EpochKek` strictly to a single recipient's FIPS 203 `ML-KEM-1024`
    /// public key using NIST SP 800-227 `KMAC256` key derivation and `AES-256-GCM` AEAD.
    ///
    /// Both the KDF transcript and the `AES-256-GCM` AAD bind `(key_epoch_id, recipient_id, aad)`
    /// (plus `recipient_pk` and `kem_ciphertext` inside `kmac256_kem_kdf`).
    pub fn wrap_for_recipient(
        &self,
        recipient_id: impl Into<String>,
        recipient_pk: &KemPublicKey,
        aad: &[u8],
    ) -> Result<WrappedEpochKek> {
        let recipient_id = recipient_id.into();
        if recipient_id.trim().is_empty() {
            return Err(QobjError::InvalidInput(
                "recipient_id must be non-empty".into(),
            ));
        }
        if recipient_pk.algorithm != KemAlgorithm::MlKem1024 {
            return Err(QobjError::Crypto(format!(
                "WrappedEpochKek requires FIPS 203 ML-KEM-1024, got {:?}",
                recipient_pk.algorithm
            )));
        }

        let (ct, ss) = MlKem1024Keypair::encapsulate(&mut OsRng, recipient_pk)
            .map_err(|e| QobjError::Crypto(format!("ML-KEM-1024 epoch wrap encapsulate: {e}")))?;
        if ct.bytes.len() != ML_KEM_1024_CT_BYTES {
            return Err(QobjError::Crypto(format!(
                "unexpected ML-KEM-1024 ciphertext length {}",
                ct.bytes.len()
            )));
        }

        let transcript = build_epoch_kek_wrap_transcript(&self.key_epoch_id, &recipient_id, aad);
        let wrap_key = kmac256_kem_kdf(
            ss.as_bytes(),
            KemAlgorithm::MlKem1024.as_str(),
            &recipient_pk.bytes,
            &ct.bytes,
            KemKdfRole::Initiator,
            transcript.as_bytes(),
            b"PQC_QOBJ_EPOCH_KEK_WRAP_KEY_V1",
        );

        let wrap_nonce = random_bytes::<EPOCH_KEK_WRAP_NONCE_BYTES>();
        let cipher = Aes256Gcm::new((&*wrap_key).into());
        let wrapped_kek = cipher
            .encrypt(
                AesNonce::from_slice(&wrap_nonce),
                Payload {
                    msg: self.kek.as_slice(),
                    aad: transcript.as_bytes(),
                },
            )
            .map_err(|_| QobjError::Crypto("AES-256-GCM EpochKek wrap failed".into()))?;

        Ok(WrappedEpochKek {
            key_epoch_id: self.key_epoch_id,
            recipient_id,
            kem_ciphertext: ct.bytes,
            wrap_nonce,
            wrapped_kek,
        })
    }

    /// Wrap this 256-bit `EpochKek` for one or more recipients (true zero-copy multi-tenancy).
    /// Fails closed on empty recipient list or duplicate/empty `recipient_id`.
    pub fn wrap_for_recipients(
        &self,
        recipients: &[(&str, &KemPublicKey)],
        aad: &[u8],
    ) -> Result<Vec<WrappedEpochKek>> {
        if recipients.is_empty() {
            return Err(QobjError::InvalidInput(
                "at least one ML-KEM-1024 recipient is required".into(),
            ));
        }
        let mut seen = std::collections::HashSet::with_capacity(recipients.len());
        let mut out = Vec::with_capacity(recipients.len());
        for (recipient_id, pk) in recipients {
            if recipient_id.trim().is_empty() {
                return Err(QobjError::InvalidInput(
                    "recipient_id must be non-empty".into(),
                ));
            }
            if !seen.insert(*recipient_id) {
                return Err(QobjError::InvalidInput(format!(
                    "duplicate recipient_id '{recipient_id}' in wrap_for_recipients"
                )));
            }
            out.push(self.wrap_for_recipient(*recipient_id, pk, aad)?);
        }
        Ok(out)
    }

    /// Decapsulate `ML-KEM-1024` and unwrap a [`WrappedEpochKek`] via NIST SP 800-227 `KMAC256`
    /// + `AES-256-GCM`, reconstructing the shared [`EpochKek`].
    ///
    /// Fails closed with [`QobjError::TamperDetected`] on wrong recipient key, wrong `aad`,
    /// malformed lengths, or any bit flip in `kem_ciphertext`, `wrap_nonce`, `wrapped_kek`,
    /// `recipient_id`, or `key_epoch_id`.
    pub fn unwrap_from_recipient(
        recipient: &MlKem1024Keypair,
        wrapped: &WrappedEpochKek,
        aad: &[u8],
    ) -> Result<Self> {
        if wrapped.recipient_id.trim().is_empty()
            || wrapped.kem_ciphertext.len() != ML_KEM_1024_CT_BYTES
            || wrapped.wrapped_kek.len() != WRAPPED_EPOCH_KEK_BYTES
        {
            return Err(QobjError::TamperDetected(
                "malformed WrappedEpochKek envelope length or empty recipient_id".into(),
            ));
        }

        let ct = KemCiphertext::new(KemAlgorithm::MlKem1024, wrapped.kem_ciphertext.clone());
        let ss = recipient.decapsulate(&ct).map_err(|_| {
            QobjError::TamperDetected("ML-KEM-1024 epoch unwrap decapsulation failed".into())
        })?;
        let pk = recipient.public_key();

        let transcript =
            build_epoch_kek_wrap_transcript(&wrapped.key_epoch_id, &wrapped.recipient_id, aad);
        let wrap_key = kmac256_kem_kdf(
            ss.as_bytes(),
            KemAlgorithm::MlKem1024.as_str(),
            &pk.bytes,
            &wrapped.kem_ciphertext,
            KemKdfRole::Initiator,
            transcript.as_bytes(),
            b"PQC_QOBJ_EPOCH_KEK_WRAP_KEY_V1",
        );

        let cipher = Aes256Gcm::new((&*wrap_key).into());
        let pt = cipher
            .decrypt(
                AesNonce::from_slice(&wrapped.wrap_nonce),
                Payload {
                    msg: wrapped.wrapped_kek.as_slice(),
                    aad: transcript.as_bytes(),
                },
            )
            .map_err(|_| {
                QobjError::TamperDetected(
                    "AES-256-GCM EpochKek unwrap authentication failed (recipient key mismatch, wrong AAD, or ciphertext tamper)".into(),
                )
            })?;
        let pt = Zeroizing::new(pt);
        if pt.len() != 32 {
            return Err(QobjError::TamperDetected(format!(
                "unwrapped EpochKek must be 32 bytes, got {}",
                pt.len()
            )));
        }
        let mut raw_kek = Zeroizing::new([0u8; 32]);
        raw_kek.copy_from_slice(&pt);
        Ok(Self::from_raw_kek(wrapped.key_epoch_id, *raw_kek))
    }

    /// Unwrap a shared [`EpochKek`] from a multi-recipient [`WrappedEpochKek`] list using
    /// `recipient`. Fails closed with [`QobjError::TamperDetected`] if `recipient` does not
    /// authenticate any envelope cleanly.
    pub fn unwrap_from_recipients(
        recipient: &MlKem1024Keypair,
        envelopes: &[WrappedEpochKek],
        aad: &[u8],
    ) -> Result<Self> {
        for wrapped in envelopes {
            if let Ok(epoch) = Self::unwrap_from_recipient(recipient, wrapped, aad) {
                return Ok(epoch);
            }
        }
        Err(QobjError::TamperDetected(
            "no WrappedEpochKek envelope matched recipient key or authenticated cleanly".into(),
        ))
    }

    /// Derive a fresh per-object 32-byte FDEK in < 1 µs via NIST SP 800-185 `KMAC256`.
    pub fn derive_object_fdek(
        &self,
        path_commit: &[u8; 32],
        nonce_seed: &[u8; 24],
    ) -> Zeroizing<[u8; 32]> {
        let mut input = [0u8; 88];
        input[0..32].copy_from_slice(&self.key_epoch_id);
        input[32..64].copy_from_slice(path_commit);
        input[64..88].copy_from_slice(nonce_seed);
        let mut out = Zeroizing::new([0u8; 32]);
        kmac256(&self.kek, &input, b"PQC_QOBJ_EPOCH_FDEK_V2", &mut *out);
        out
    }
}

/// Compute FIPS 202 `SHA3-256`.
pub fn sha3_256(data: &[u8]) -> [u8; 32] {
    Sha3_256::digest(data).into()
}

/// Compute FIPS 202 `SHA3-512`.
pub fn sha3_512(data: &[u8]) -> [u8; 64] {
    Sha3_512::digest(data).into()
}

/// Constant-time 32-byte equality comparison.
pub fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    a.ct_eq(b).into()
}

/// Sample `N` cryptographically secure random bytes from `OsRng`.
pub fn random_bytes<const N: usize>() -> [u8; N] {
    let mut out = [0u8; N];
    OsRng.fill_bytes(&mut out);
    out
}

/// Compute canonical domain-separated object-path commitment (`PathCommit`).
pub fn path_commitment(object_path: &str) -> [u8; 32] {
    let mut h = Sha3_256::new();
    h.update(b"PQC_QOBJ_PATH_V1");
    h.update((object_path.len() as u64).to_le_bytes());
    h.update(object_path.as_bytes());
    h.finalize().into()
}

/// Encapsulate a fresh per-object 32-byte File Data Encryption Key (FDEK) under `recipient_pk`
/// (`ML-KEM-1024`), binding `key_epoch_id`, `path_commit`, and `nonce_seed` via NIST SP 800-227.
pub fn encapsulate_object_fdek(
    recipient_pk: &KemPublicKey,
    key_epoch_id: &[u8; 32],
    path_commit: &[u8; 32],
    nonce_seed: &[u8; 24],
) -> Result<([u8; ML_KEM_1024_CT_BYTES], Zeroizing<[u8; 32]>)> {
    if recipient_pk.algorithm != KemAlgorithm::MlKem1024 {
        return Err(QobjError::Crypto(format!(
            "QOBJ requires FIPS 203 ML-KEM-1024, got {:?}",
            recipient_pk.algorithm
        )));
    }
    let (ct, ss) = MlKem1024Keypair::encapsulate(&mut OsRng, recipient_pk)
        .map_err(|e| QobjError::Crypto(format!("ML-KEM-1024 encapsulate: {e}")))?;

    let ct_arr: [u8; ML_KEM_1024_CT_BYTES] = ct.bytes.as_slice().try_into().map_err(|_| {
        QobjError::Crypto(format!(
            "unexpected ML-KEM-1024 ciphertext length {}",
            ct.bytes.len()
        ))
    })?;

    let mut transcript = Transcript::new(b"PQC_QOBJ_FDEK_V1");
    transcript.append_bytes(b"key_epoch_id", key_epoch_id);
    transcript.append_bytes(b"path_commit", path_commit);
    transcript.append_bytes(b"nonce_seed", nonce_seed);

    let fdek = kmac256_kem_kdf(
        ss.as_bytes(),
        KemAlgorithm::MlKem1024.as_str(),
        &recipient_pk.bytes,
        &ct_arr,
        KemKdfRole::Initiator,
        transcript.as_bytes(),
        b"PQC_QOBJ_FDEK_KEY_V1",
    );

    Ok((ct_arr, fdek))
}

/// Decapsulate the per-object 32-byte FDEK from a `QOBJ v1` header.
pub fn decapsulate_object_fdek(
    recipient: &MlKem1024Keypair,
    key_epoch_id: &[u8; 32],
    path_commit: &[u8; 32],
    nonce_seed: &[u8; 24],
    kem_ct: &[u8; ML_KEM_1024_CT_BYTES],
) -> Result<Zeroizing<[u8; 32]>> {
    let ct = KemCiphertext::new(KemAlgorithm::MlKem1024, kem_ct.to_vec());
    let ss = recipient
        .decapsulate(&ct)
        .map_err(|e| QobjError::Crypto(format!("ML-KEM-1024 decapsulate: {e}")))?;
    let pk = recipient.public_key();

    let mut transcript = Transcript::new(b"PQC_QOBJ_FDEK_V1");
    transcript.append_bytes(b"key_epoch_id", key_epoch_id);
    transcript.append_bytes(b"path_commit", path_commit);
    transcript.append_bytes(b"nonce_seed", nonce_seed);

    let fdek = kmac256_kem_kdf(
        ss.as_bytes(),
        KemAlgorithm::MlKem1024.as_str(),
        &pk.bytes,
        kem_ct,
        KemKdfRole::Initiator,
        transcript.as_bytes(),
        b"PQC_QOBJ_FDEK_KEY_V1",
    );

    Ok(fdek)
}

/// Compute the 32-byte `KMAC256` header authentication tag over `header_prefix`.
pub fn compute_header_mac(fdek: &[u8; 32], header_prefix: &[u8]) -> [u8; 32] {
    kmac256_32(fdek, header_prefix, b"PQC_QOBJ_HEADER_MAC_V1")
}

/// Compute the 32-byte `KMAC256` trailer authentication tag for streaming `QOBJ v2` objects.
pub fn compute_trailer_mac(fdek: &[u8; 32], trailer_prefix: &[u8]) -> [u8; 32] {
    kmac256_32(fdek, trailer_prefix, b"PQC_QOBJ_TRAILER_MAC_V2")
}

/// Derive independent per-block 256-bit key (`32 B`) and deterministic 192-bit nonce
/// (`24 B`, truncated to 96-bit for `AES-256-GCM`) from `(fdek, nonce_seed, block_index)` via `KMAC256`.
pub fn derive_block_key_and_nonce(
    fdek: &[u8; 32],
    nonce_seed: &[u8; 24],
    block_index: u64,
) -> (Zeroizing<[u8; 32]>, [u8; 24]) {
    let mut input = [0u8; 32];
    input[..24].copy_from_slice(nonce_seed);
    input[24..32].copy_from_slice(&block_index.to_le_bytes());

    let mut out = Zeroizing::new([0u8; 56]);
    kmac256(fdek, &input, b"PQC_QOBJ_BLOCK_KEY_NONCE_V1", &mut *out);

    let mut key = Zeroizing::new([0u8; 32]);
    key.copy_from_slice(&out[..32]);
    let mut nonce = [0u8; 24];
    nonce.copy_from_slice(&out[32..56]);
    (key, nonce)
}

/// Construct canonical block AAD preventing cross-object swap, block reordering, and truncation.
pub fn build_block_aad(
    path_commit: &[u8; 32],
    key_epoch_id: &[u8; 32],
    block_index: u64,
    stored_len: u64,
    plaintext_len: u64,
    flags: u16,
    is_pad_block: bool,
) -> [u8; 91] {
    let mut aad = [0u8; 91];
    aad[0..32].copy_from_slice(path_commit);
    aad[32..64].copy_from_slice(key_epoch_id);
    aad[64..72].copy_from_slice(&block_index.to_le_bytes());
    aad[72..80].copy_from_slice(&stored_len.to_le_bytes());
    aad[80..88].copy_from_slice(&plaintext_len.to_le_bytes());
    aad[88..90].copy_from_slice(&flags.to_le_bytes());
    aad[90] = u8::from(is_pad_block);
    aad
}

/// Encrypt a single block using `XChaCha20-Poly1305` (backward-compatible helper).
pub fn seal_block(
    key: &[u8; 32],
    nonce: &[u8; 24],
    aad: &[u8],
    plaintext: &[u8],
) -> Result<Vec<u8>> {
    seal_block_with_cipher(CipherSuite::XChaCha20Poly1305, key, nonce, aad, plaintext)
}

/// Decrypt a single block using `XChaCha20-Poly1305` (backward-compatible helper).
pub fn open_block(
    key: &[u8; 32],
    nonce: &[u8; 24],
    aad: &[u8],
    ciphertext: &[u8],
) -> Result<Zeroizing<Vec<u8>>> {
    open_block_with_cipher(CipherSuite::XChaCha20Poly1305, key, nonce, aad, ciphertext)
}

/// Encrypt a single block with the selected [`CipherSuite`] (output is `plaintext.len() + 16`).
pub fn seal_block_with_cipher(
    cipher_suite: CipherSuite,
    key: &[u8; 32],
    nonce: &[u8; 24],
    aad: &[u8],
    plaintext: &[u8],
) -> Result<Vec<u8>> {
    match cipher_suite {
        CipherSuite::XChaCha20Poly1305 => {
            let cipher = XChaCha20Poly1305::new(key.into());
            cipher
                .encrypt(
                    nonce.into(),
                    Payload {
                        msg: plaintext,
                        aad,
                    },
                )
                .map_err(|_| QobjError::Crypto("XChaCha20-Poly1305 block encrypt failed".into()))
        }
        CipherSuite::Aes256Gcm => {
            let cipher = Aes256Gcm::new(key.into());
            let aes_nonce = AesNonce::from_slice(&nonce[..12]);
            cipher
                .encrypt(
                    aes_nonce,
                    Payload {
                        msg: plaintext,
                        aad,
                    },
                )
                .map_err(|_| QobjError::Crypto("AES-256-GCM block encrypt failed".into()))
        }
    }
}

/// Decrypt and authenticate a single block with the selected [`CipherSuite`] (fails closed on tamper).
pub fn open_block_with_cipher(
    cipher_suite: CipherSuite,
    key: &[u8; 32],
    nonce: &[u8; 24],
    aad: &[u8],
    ciphertext: &[u8],
) -> Result<Zeroizing<Vec<u8>>> {
    match cipher_suite {
        CipherSuite::XChaCha20Poly1305 => {
            let cipher = XChaCha20Poly1305::new(key.into());
            let pt = cipher
                .decrypt(nonce.into(), Payload { msg: ciphertext, aad })
                .map_err(|_| {
                    QobjError::TamperDetected(
                        "XChaCha20-Poly1305 block authentication failed (tampered or wrong key/path)"
                            .into(),
                    )
                })?;
            Ok(Zeroizing::new(pt))
        }
        CipherSuite::Aes256Gcm => {
            let cipher = Aes256Gcm::new(key.into());
            let aes_nonce = AesNonce::from_slice(&nonce[..12]);
            let pt = cipher
                .decrypt(
                    aes_nonce,
                    Payload {
                        msg: ciphertext,
                        aad,
                    },
                )
                .map_err(|_| {
                    QobjError::TamperDetected(
                        "AES-256-GCM block authentication failed (tampered or wrong key/path)"
                            .into(),
                    )
                })?;
            Ok(Zeroizing::new(pt))
        }
    }
}
