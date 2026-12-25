//! Zeroizing `QOBJ` header/FDEK LRU cache and ephemeral-key `EncryptedBlockCache`.

use std::num::NonZeroUsize;

use chacha20poly1305::aead::OsRng;
use lru::LruCache;
use parking_lot::Mutex;
use pqc_certs::profile::kmac256;
use pqc_qobj::QobjHeader;
use pqc_qobj::crypto::{open_block, random_bytes, seal_block};
use rand::RngCore;
use zeroize::{Zeroize, Zeroizing};

use crate::{PqcStoreError, Result};

/// Cached unlocked `QOBJ` header paired with its `Zeroizing` 32-byte per-object FDEK.
#[derive(Clone)]
pub struct CachedQobjHeader {
    pub header: QobjHeader,
    pub fdek: Zeroizing<[u8; 32]>,
}

/// Bounded, thread-safe LRU cache of unlocked `QOBJ` headers & FDEKs.
pub struct ZeroizingHeaderCache {
    inner: Mutex<LruCache<String, CachedQobjHeader>>,
}

impl ZeroizingHeaderCache {
    pub fn new(capacity: usize) -> Self {
        let cap = NonZeroUsize::new(capacity.max(1)).unwrap();
        Self {
            inner: Mutex::new(LruCache::new(cap)),
        }
    }

    pub fn get(&self, cache_key: &str) -> Option<CachedQobjHeader> {
        self.inner.lock().get(cache_key).cloned()
    }

    pub fn put(&self, cache_key: String, entry: CachedQobjHeader) {
        self.inner.lock().put(cache_key, entry);
    }

    pub fn invalidate_path_prefix(&self, path: &str) {
        let mut guard = self.inner.lock();
        let keys: Vec<String> = guard
            .iter()
            .filter_map(|(k, _)| {
                if k == path || k.starts_with(&format!("{path}@")) {
                    Some(k.clone())
                } else {
                    None
                }
            })
            .collect();
        for k in keys {
            guard.pop(&k);
        }
    }

    /// Immediately evict and zeroize all cached FDEKs.
    pub fn clear_and_zeroize(&self) {
        self.inner.lock().clear();
    }
}

/// Ephemeral-boot-key `XChaCha20-Poly1305` block cache wrapper for local NVMe spill safety.
pub struct EncryptedBlockCache {
    boot_key: Mutex<Option<Zeroizing<[u8; 32]>>>,
    epoch_salt: [u8; 16],
}

impl EncryptedBlockCache {
    pub fn new_ephemeral() -> Self {
        let mut key = Zeroizing::new([0u8; 32]);
        OsRng.fill_bytes(&mut *key);
        let epoch_salt = random_bytes::<16>();
        Self {
            boot_key: Mutex::new(Some(key)),
            epoch_salt,
        }
    }

    pub fn seal_cached_block(&self, cache_key: &[u8], plaintext_block: &[u8]) -> Result<Vec<u8>> {
        let guard = self.boot_key.lock();
        let root = guard.as_ref().ok_or(PqcStoreError::VaultLocked)?;

        let nonce = random_bytes::<24>();
        let mut subkey = Zeroizing::new([0u8; 32]);
        let mut kdf_in = Vec::with_capacity(16 + cache_key.len());
        kdf_in.extend_from_slice(&self.epoch_salt);
        kdf_in.extend_from_slice(cache_key);
        kmac256(
            root.as_slice(),
            &kdf_in,
            b"PQC_OBJECT_STORE_ENC_CACHE_V1",
            &mut *subkey,
        );

        let ct = seal_block(&subkey, &nonce, cache_key, plaintext_block)?;
        let mut out = Vec::with_capacity(24 + ct.len());
        out.extend_from_slice(&nonce);
        out.extend_from_slice(&ct);
        Ok(out)
    }

    pub fn open_cached_block(
        &self,
        cache_key: &[u8],
        sealed_block: &[u8],
    ) -> Result<Zeroizing<Vec<u8>>> {
        if sealed_block.len() < 24 + 16 {
            return Err(PqcStoreError::Qobj(pqc_qobj::QobjError::InvalidFormat(
                "encrypted cache block truncated".into(),
            )));
        }
        let guard = self.boot_key.lock();
        let root = guard.as_ref().ok_or(PqcStoreError::VaultLocked)?;

        let nonce: [u8; 24] = sealed_block[..24].try_into().unwrap();
        let mut subkey = Zeroizing::new([0u8; 32]);
        let mut kdf_in = Vec::with_capacity(16 + cache_key.len());
        kdf_in.extend_from_slice(&self.epoch_salt);
        kdf_in.extend_from_slice(cache_key);
        kmac256(
            root.as_slice(),
            &kdf_in,
            b"PQC_OBJECT_STORE_ENC_CACHE_V1",
            &mut *subkey,
        );

        Ok(open_block(&subkey, &nonce, cache_key, &sealed_block[24..])?)
    }

    pub fn wipe(&self) {
        let mut guard = self.boot_key.lock();
        if let Some(mut k) = guard.take() {
            k.zeroize();
        }
    }

    pub fn is_locked(&self) -> bool {
        self.boot_key.lock().is_none()
    }
}
