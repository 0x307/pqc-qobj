//! Object- and stripe-level GF(2^8) Reed-Solomon `k`-of-`n` erasure coding powered by
//! `pqc-privacy::erasure`.
//!
//! Unlike per-64 KiB chunk sharding (which causes 5× small-file inode explosion), `pqc-qobj`
//! applies Reed-Solomon erasure coding asynchronously at the **whole-object or multi-MiB stripe
//! level** on cold/compacted objects (e.g. `RS(3, 5)` or `RS(6, 8)`).

use privacy::erasure::{join as rs_join, split as rs_split};
use serde::{Deserialize, Serialize};

use crate::crypto::{ct_eq_32, sha3_256};
use crate::{QobjError, Result};

/// Default cold-archive Reed-Solomon parity parameters (`6`-of-`8` = 1.33× storage overhead,
/// tolerates 2 lost/corrupted shards per stripe).
pub const DEFAULT_ARCHIVE_RS_K: usize = 6;
pub const DEFAULT_ARCHIVE_RS_N: usize = 8;

/// Authenticated Reed-Solomon erasure shard for an archived `QOBJ` object or stripe.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QobjErasureShard {
    pub object_id: [u8; 32],
    pub stripe_index: u32,
    pub shard_index: u16,
    pub k: u16,
    pub n: u16,
    pub original_stripe_len: u64,
    pub stripe_sha3_256: [u8; 32],
    pub shard_sha3_256: [u8; 32],
    pub data: Vec<u8>,
}

/// Summary of an erasure-coded `QOBJ` stripe reconstruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReconstructedStripe {
    pub bytes: Vec<u8>,
    pub intact_shards: usize,
    pub missing_or_corrupt_shards: usize,
    pub healed: bool,
}

/// Encode an encrypted `QOBJ` object (or multi-MiB stripe) into `n` SHA3-256-authenticated
/// Reed-Solomon shards where any `k` intact shards reconstruct the exact stripe.
pub fn encode_rs_stripe(
    object_id: [u8; 32],
    stripe_index: u32,
    qobj_stripe_bytes: &[u8],
    k: usize,
    n: usize,
) -> Result<Vec<QobjErasureShard>> {
    if k == 0 || n < k || n > 64 {
        return Err(QobjError::Erasure(format!(
            "invalid Reed-Solomon parameters k={k}, n={n} (require 1 <= k <= n <= 64)"
        )));
    }
    let stripe_sha3_256 = sha3_256(qobj_stripe_bytes);
    let padded_len = if qobj_stripe_bytes.is_empty() {
        k
    } else {
        qobj_stripe_bytes.len().div_ceil(k) * k
    };
    let mut padded = Vec::with_capacity(padded_len);
    padded.extend_from_slice(qobj_stripe_bytes);
    padded.resize(padded_len, 0u8);

    let raw_shards = rs_split(&padded, k, n)
        .map_err(|e| QobjError::Erasure(format!("pqc-privacy RS split failed: {e}")))?;

    let mut out = Vec::with_capacity(n);
    for (idx, shard_data) in raw_shards.into_iter().enumerate() {
        let shard_sha3_256 = sha3_256(&shard_data);
        out.push(QobjErasureShard {
            object_id,
            stripe_index,
            shard_index: idx as u16,
            k: k as u16,
            n: n as u16,
            original_stripe_len: qobj_stripe_bytes.len() as u64,
            stripe_sha3_256,
            shard_sha3_256,
            data: shard_data,
        });
    }
    Ok(out)
}

/// Reconstruct an encrypted `QOBJ` stripe from `n` optional shards, automatically rejecting
/// corrupted shards (via `SHA3-256`) and self-healing as long as at least `k` shards are intact.
pub fn reconstruct_rs_stripe(
    expected_object_id: &[u8; 32],
    expected_stripe_sha3: &[u8; 32],
    shards: &[Option<QobjErasureShard>],
) -> Result<ReconstructedStripe> {
    let mut k_opt: Option<usize> = None;
    let mut n_opt: Option<usize> = None;
    let mut orig_len_opt: Option<usize> = None;
    let mut intact_shards = 0usize;
    let mut missing_or_corrupt_shards = 0usize;

    let mut verified_slots: Vec<Option<Vec<u8>>> = Vec::with_capacity(shards.len());

    for (slot_idx, maybe_shard) in shards.iter().enumerate() {
        match maybe_shard {
            Some(s) => {
                let id_ok = ct_eq_32(&s.object_id, expected_object_id);
                let stripe_ok = ct_eq_32(&s.stripe_sha3_256, expected_stripe_sha3);
                let idx_ok = s.shard_index as usize == slot_idx;
                let hash_ok = ct_eq_32(&sha3_256(&s.data), &s.shard_sha3_256);

                if id_ok && stripe_ok && idx_ok && hash_ok {
                    k_opt.get_or_insert(s.k as usize);
                    n_opt.get_or_insert(s.n as usize);
                    orig_len_opt.get_or_insert(s.original_stripe_len as usize);
                    intact_shards += 1;
                    verified_slots.push(Some(s.data.clone()));
                } else {
                    missing_or_corrupt_shards += 1;
                    verified_slots.push(None);
                }
            }
            None => {
                missing_or_corrupt_shards += 1;
                verified_slots.push(None);
            }
        }
    }

    let k = k_opt.ok_or_else(|| QobjError::Erasure("no intact shards available".into()))?;
    let n = n_opt.unwrap_or(shards.len());
    let orig_len = orig_len_opt.unwrap_or(0);

    if intact_shards < k {
        return Err(QobjError::Erasure(format!(
            "insufficient intact Reed-Solomon shards: have {intact_shards}, need {k} of {n}"
        )));
    }

    let mut rebuilt = rs_join(&verified_slots, k, n)
        .map_err(|e| QobjError::Erasure(format!("pqc-privacy RS join failed: {e}")))?;
    if rebuilt.len() < orig_len {
        return Err(QobjError::TamperDetected(format!(
            "reconstructed RS stripe len {} < expected {}",
            rebuilt.len(),
            orig_len
        )));
    }
    rebuilt.truncate(orig_len);

    if !ct_eq_32(&sha3_256(&rebuilt), expected_stripe_sha3) {
        return Err(QobjError::TamperDetected(
            "reconstructed RS stripe SHA3-256 mismatch".into(),
        ));
    }

    Ok(ReconstructedStripe {
        bytes: rebuilt,
        intact_shards,
        missing_or_corrupt_shards,
        healed: missing_or_corrupt_shards > 0,
    })
}
