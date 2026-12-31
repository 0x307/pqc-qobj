//! CPU reference batch verification primitive for `QOBJ v2` `AES-256-GCM` + `SHA3-512` chunks.
//!
//! Provides a pure-Rust, `#![forbid(unsafe_code)]`, `rayon`-parallel CPU reference oracle and
//! [`QobjChunkBatchVerifier`] trait for verifying batches of `QOBJ v2` `AES-256-GCM` chunks
//! with constant-time `SHA3-512` plaintext digest verification. External hardware accelerators
//! (e.g. closed GPU backends) implement [`QobjChunkBatchVerifier`] and prove 0-divergence
//! equivalence against [`CpuQobjChunkBatchVerifier`].

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use subtle::ConstantTimeEq;

use crate::crypto::{CipherSuite, open_block_with_cipher, seal_block_with_cipher, sha3_512};
use crate::{QobjError, Result};

/// A single `QOBJ v2` `AES-256-GCM` + `SHA3-512` chunk suitable for batched verification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedAes256GcmChunk {
    /// Logical chunk identifier (e.g. object path + block index).
    pub chunk_id: String,
    /// Authenticated associated data bound to the `AES-256-GCM` tag.
    pub aad: Vec<u8>,
    /// `96-bit` `AES-256-GCM` nonce (`12` bytes).
    pub nonce_12: [u8; 12],
    /// `AES-256-GCM` ciphertext `||` `16`-byte GHASH authentication tag.
    pub ciphertext: Vec<u8>,
    /// Expected FIPS 202 `SHA3-512` digest (`64` bytes) of the authenticated plaintext.
    pub expected_plaintext_sha3_512: Vec<u8>,
}

impl VerifiedAes256GcmChunk {
    /// Seal `plaintext` into a `QOBJ v2` `AES-256-GCM` + `SHA3-512` verifiable chunk.
    pub fn seal(
        chunk_id: impl Into<String>,
        key_32: &[u8; 32],
        nonce_12: [u8; 12],
        aad: &[u8],
        plaintext: &[u8],
    ) -> Result<Self> {
        let mut nonce_24 = [0u8; 24];
        nonce_24[..12].copy_from_slice(&nonce_12);
        let ciphertext =
            seal_block_with_cipher(CipherSuite::Aes256Gcm, key_32, &nonce_24, aad, plaintext)?;
        let digest = sha3_512(plaintext);
        Ok(Self {
            chunk_id: chunk_id.into(),
            aad: aad.to_vec(),
            nonce_12,
            ciphertext,
            expected_plaintext_sha3_512: digest.to_vec(),
        })
    }

    /// Return the expected plaintext digest as a `sha3-512:<128 lowercase hex>` string.
    pub fn expected_sha3_512_prefixed(&self) -> String {
        format!(
            "sha3-512:{}",
            hex::encode(&self.expected_plaintext_sha3_512)
        )
    }

    /// Fail-closed `AES-256-GCM` open + constant-time `SHA3-512` integrity verification.
    ///
    /// Returns the verified 64-byte `SHA3-512` digest of the plaintext on success, or
    /// [`QobjError::TamperDetected`] on AEAD tag failure or digest mismatch.
    pub fn open_and_verify(&self, key_32: &[u8; 32]) -> Result<[u8; 64]> {
        if self.expected_plaintext_sha3_512.len() != 64 {
            return Err(QobjError::InvalidInput(format!(
                "expected_plaintext_sha3_512 must be 64 bytes on chunk '{}', got {}",
                self.chunk_id,
                self.expected_plaintext_sha3_512.len()
            )));
        }
        let mut nonce_24 = [0u8; 24];
        nonce_24[..12].copy_from_slice(&self.nonce_12);
        let plaintext = open_block_with_cipher(
            CipherSuite::Aes256Gcm,
            key_32,
            &nonce_24,
            &self.aad,
            &self.ciphertext,
        )?;
        let actual = sha3_512(&plaintext);
        let matches: bool = actual
            .as_slice()
            .ct_eq(self.expected_plaintext_sha3_512.as_slice())
            .into();
        if !matches {
            return Err(QobjError::TamperDetected(format!(
                "SHA3-512 plaintext digest mismatch on chunk '{}'",
                self.chunk_id
            )));
        }
        Ok(actual)
    }
}

/// Deterministic per-chunk accept/reject verdict produced by a [`QobjChunkBatchVerifier`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkBatchVerdict {
    pub chunk_id: String,
    pub accepted: bool,
    pub plaintext_sha3_512: Option<Vec<u8>>,
    pub error: Option<String>,
}

/// Pluggable batch verifier trait for `QOBJ v2` `AES-256-GCM` + `SHA3-512` chunks.
pub trait QobjChunkBatchVerifier: Send + Sync {
    /// Verify every `(chunk, key_32)` pair in order, returning one deterministic verdict per input.
    fn verify_chunks(
        &self,
        items: &[(&VerifiedAes256GcmChunk, [u8; 32])],
    ) -> Vec<ChunkBatchVerdict>;
}

/// Reference CPU batch verifier using `rayon` parallel lanes for batches of `>= 8` chunks.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuQobjChunkBatchVerifier;

impl CpuQobjChunkBatchVerifier {
    fn verify_one(chunk: &VerifiedAes256GcmChunk, key_32: &[u8; 32]) -> ChunkBatchVerdict {
        match chunk.open_and_verify(key_32) {
            Ok(digest) => ChunkBatchVerdict {
                chunk_id: chunk.chunk_id.clone(),
                accepted: true,
                plaintext_sha3_512: Some(digest.to_vec()),
                error: None,
            },
            Err(e) => ChunkBatchVerdict {
                chunk_id: chunk.chunk_id.clone(),
                accepted: false,
                plaintext_sha3_512: None,
                error: Some(e.to_string()),
            },
        }
    }
}

impl QobjChunkBatchVerifier for CpuQobjChunkBatchVerifier {
    fn verify_chunks(
        &self,
        items: &[(&VerifiedAes256GcmChunk, [u8; 32])],
    ) -> Vec<ChunkBatchVerdict> {
        if items.len() >= 8 {
            items
                .par_iter()
                .map(|(chunk, key)| Self::verify_one(chunk, key))
                .collect()
        } else {
            items
                .iter()
                .map(|(chunk, key)| Self::verify_one(chunk, key))
                .collect()
        }
    }
}

/// Convenience helper invoking [`CpuQobjChunkBatchVerifier`] over a slice of `(chunk, key_32)` pairs.
pub fn verify_chunks_batch_cpu(
    items: &[(&VerifiedAes256GcmChunk, [u8; 32])],
) -> Vec<ChunkBatchVerdict> {
    CpuQobjChunkBatchVerifier.verify_chunks(items)
}

/// Input entry for [`verify_qobj_v2_frames_batch`] operating directly on a serialized `QOBJ v2`
/// container (`QobjHeader` + encrypted chunk frames + optional streaming trailer).
#[derive(Clone, Copy)]
pub struct QobjContainerFrameInput<'a> {
    /// Logical identifier for reporting verdicts.
    pub object_id: &'a str,
    /// Object path bound into the `QOBJ v2` header & per-chunk AAD.
    pub object_path: &'a str,
    /// Full serialized `QOBJ v2` bytes (`header || encrypted chunk frames [|| trailer]`).
    pub qobj_bytes: &'a [u8],
    /// Epoch KEK used to unlock the `QOBJ v2` header and verify every encrypted chunk frame.
    pub epoch: &'a crate::EpochKek,
    /// Optional expected FIPS 202 `SHA3-512` digest of the authenticated plaintext.
    pub expected_plaintext_sha3_512: Option<&'a [u8; 64]>,
}

/// Deterministic accept/reject verdict for a single serialized `QOBJ v2` container.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QobjContainerBatchVerdict {
    pub object_id: String,
    pub accepted: bool,
    pub blocks_verified: u64,
    pub logical_len: u64,
    pub plaintext_sha3_512: Option<Vec<u8>>,
    pub error: Option<String>,
}

fn verify_one_qobj_v2_container(input: &QobjContainerFrameInput<'_>) -> QobjContainerBatchVerdict {
    let header = match crate::QobjHeader::parse_unverified(input.qobj_bytes) {
        Ok(h) => h,
        Err(e) => {
            return QobjContainerBatchVerdict {
                object_id: input.object_id.to_string(),
                accepted: false,
                blocks_verified: 0,
                logical_len: 0,
                plaintext_sha3_512: None,
                error: Some(e.to_string()),
            };
        }
    };
    match crate::open_bytes_with_epoch(input.epoch, input.object_path, input.qobj_bytes) {
        Ok((verified_hdr, plaintext)) => {
            let actual_sha3 = sha3_512(&plaintext);
            if let Some(expected) = input.expected_plaintext_sha3_512 {
                let eq: bool = actual_sha3.as_slice().ct_eq(expected.as_slice()).into();
                if !eq {
                    return QobjContainerBatchVerdict {
                        object_id: input.object_id.to_string(),
                        accepted: false,
                        blocks_verified: 0,
                        logical_len: 0,
                        plaintext_sha3_512: None,
                        error: Some(format!(
                            "SHA3-512 plaintext digest mismatch on QOBJ v2 object '{}'",
                            input.object_id
                        )),
                    };
                }
            }
            let block_size = (verified_hdr.block_size as u64).max(1);
            let blocks_verified = verified_hdr.plaintext_len.div_ceil(block_size).max(1);
            let _ = header;
            QobjContainerBatchVerdict {
                object_id: input.object_id.to_string(),
                accepted: true,
                blocks_verified,
                logical_len: verified_hdr.plaintext_len,
                plaintext_sha3_512: Some(actual_sha3.to_vec()),
                error: None,
            }
        }
        Err(e) => QobjContainerBatchVerdict {
            object_id: input.object_id.to_string(),
            accepted: false,
            blocks_verified: 0,
            logical_len: 0,
            plaintext_sha3_512: None,
            error: Some(e.to_string()),
        },
    }
}

/// Batch-verify real serialized `QOBJ v2` container frames (`QobjHeader` + chunk AEAD frames +
/// Merkle/tree integrity + optional `SHA3-512` plaintext check) using `rayon` parallel CPU lanes.
pub fn verify_qobj_v2_frames_batch(
    items: &[QobjContainerFrameInput<'_>],
) -> Vec<QobjContainerBatchVerdict> {
    if items.len() >= 4 {
        items.par_iter().map(verify_one_qobj_v2_container).collect()
    } else {
        items.iter().map(verify_one_qobj_v2_container).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_batch_verifier_accepts_valid_and_rejects_all_tamper_vectors() {
        let key = [0x4Au8; 32];
        let wrong_key = [0x4Bu8; 32];

        let mut chunks = Vec::new();
        for i in 0u32..32 {
            let mut nonce = [0u8; 12];
            nonce[..4].copy_from_slice(&i.to_le_bytes());
            let payload = format!("qobj-v2-chunk-payload-{i:04}");
            let c = VerifiedAes256GcmChunk::seal(
                format!("chunk-{i:04}"),
                &key,
                nonce,
                b"aad-v2",
                payload.as_bytes(),
            )
            .unwrap();
            chunks.push((c, key, true));
        }

        // 1-bit ciphertext tamper
        let mut bad_ct = chunks[0].0.clone();
        bad_ct.chunk_id = "bad-ct".into();
        bad_ct.ciphertext[0] ^= 0x01;
        chunks.push((bad_ct, key, false));

        // 1-bit AAD tamper
        let mut bad_aad = chunks[1].0.clone();
        bad_aad.chunk_id = "bad-aad".into();
        bad_aad.aad[0] ^= 0x80;
        chunks.push((bad_aad, key, false));

        // Wrong key
        let mut bad_key = chunks[2].0.clone();
        bad_key.chunk_id = "bad-key".into();
        chunks.push((bad_key, wrong_key, false));

        // Digest tamper
        let mut bad_digest = chunks[3].0.clone();
        bad_digest.chunk_id = "bad-digest".into();
        bad_digest.expected_plaintext_sha3_512[0] ^= 0xFF;
        chunks.push((bad_digest, key, false));

        let refs: Vec<(&VerifiedAes256GcmChunk, [u8; 32])> =
            chunks.iter().map(|(c, k, _)| (c, *k)).collect();
        let verdicts = verify_chunks_batch_cpu(&refs);
        assert_eq!(verdicts.len(), chunks.len());
        for (v, (c, _, expect_ok)) in verdicts.iter().zip(chunks.iter()) {
            assert_eq!(v.chunk_id, c.chunk_id);
            assert_eq!(
                v.accepted, *expect_ok,
                "verdict mismatch for {}: {:?}",
                v.chunk_id, v.error
            );
            assert_eq!(v.plaintext_sha3_512.is_some(), *expect_ok);
        }
    }

    #[test]
    fn qobj_v2_container_frames_batch_verify_and_tamper_detection() {
        let epoch = crate::EpochKek::generate_shared([0x77u8; 32]);
        let wrong_epoch = crate::EpochKek::generate_shared([0x88u8; 32]);
        let cfg = crate::QobjConfig::data_lake(epoch.key_epoch_id);

        let mut sealed_objs: Vec<(String, String, Vec<u8>, [u8; 64])> = Vec::new();
        for i in 0..6 {
            let path = format!("lake/tenant-a/part-{i:04}.parquet");
            let pt = format!("real-qobj-v2-frame-payload-{i:04}-{}", "A".repeat(4096)).into_bytes();
            let digest = sha3_512(&pt);
            let (_hdr, bytes) = crate::seal_bytes_with_epoch(&epoch, &path, &pt, &cfg).unwrap();
            sealed_objs.push((format!("obj-{i}"), path, bytes, digest));
        }

        // Tamper 1 bit in the encrypted chunk body of object 0
        let mut tampered_frame = sealed_objs[0].2.clone();
        let last = tampered_frame.len() - 1;
        tampered_frame[last] ^= 0x01;

        let wrong_digest = [0xFFu8; 64];

        let mut inputs = Vec::new();
        for (id, path, bytes, digest) in &sealed_objs {
            inputs.push(QobjContainerFrameInput {
                object_id: id,
                object_path: path,
                qobj_bytes: bytes,
                epoch: &epoch,
                expected_plaintext_sha3_512: Some(digest),
            });
        }
        inputs.push(QobjContainerFrameInput {
            object_id: "tampered-frame",
            object_path: &sealed_objs[0].1,
            qobj_bytes: &tampered_frame,
            epoch: &epoch,
            expected_plaintext_sha3_512: None,
        });
        inputs.push(QobjContainerFrameInput {
            object_id: "wrong-epoch",
            object_path: &sealed_objs[1].1,
            qobj_bytes: &sealed_objs[1].2,
            epoch: &wrong_epoch,
            expected_plaintext_sha3_512: None,
        });
        inputs.push(QobjContainerFrameInput {
            object_id: "wrong-digest",
            object_path: &sealed_objs[2].1,
            qobj_bytes: &sealed_objs[2].2,
            epoch: &epoch,
            expected_plaintext_sha3_512: Some(&wrong_digest),
        });

        let verdicts = verify_qobj_v2_frames_batch(&inputs);
        assert_eq!(verdicts.len(), 9);
        for v in &verdicts[..6] {
            assert!(v.accepted, "expected valid QOBJ v2 object to pass: {v:?}");
            assert!(v.blocks_verified >= 1);
            assert!(v.logical_len > 4096);
        }
        assert!(
            !verdicts[6].accepted,
            "tampered chunk frame must fail closed"
        );
        assert!(!verdicts[7].accepted, "wrong epoch must fail closed");
        assert!(!verdicts[8].accepted, "digest mismatch must fail closed");
    }
}
