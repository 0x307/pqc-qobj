#![forbid(unsafe_code)]

//! `pqc-object-store` — Pure Post-Quantum `object_store::ObjectStore` decorator & S3-equivalent
//! HTTP/2 gateway over `pqc-qobj` (`QOBJ v1 / v2`).
//!
//! Part of the **Hx4 Open-Source Primitives** (`https://hx4.io/crates`) — built by `0x307`.
//!
//! Key capabilities:
//! - **$O(1)$ random-access `get_range` / `get_ranges`** (including on streamed objects)
//! - **1-RTT coalesced cold full-object reads** (eliminating 3-RTT `head` + `header` + `body` overhead)
//! - **True $O(\text{BlockSize})$ streaming `MultipartUpload`** (no full-object RAM buffering!)
//! - **Epoch-KEK `QOBJ v2` fast-path** (`192 B` header, < 1 µs KDF) + hardware `AES-256-GCM`
//! - **Atomic conditional writes (`PutMode::Create` / `PutMode::Update`)** for SlateDB / Iceberg fencing
//! - **S3-equivalent HTTP gateway (`s3_gateway`)** for Kafka, Redpanda, Flink, Iceberg, Trino & DuckDB

pub mod cache;
#[cfg(feature = "s3-gateway")]
pub mod s3_gateway;

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use futures::StreamExt;
use futures::stream::BoxStream;
use object_store::path::Path;
use object_store::{
    Attributes, CopyMode, CopyOptions, GetOptions, GetRange, GetResult, GetResultPayload,
    ListResult, MultipartUpload, ObjectMeta, ObjectStore, ObjectStoreExt, PutMode,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, UploadPart,
};
use parking_lot::RwLock;
use pqc_kem::fips203::MlKem1024Keypair;
use pqc_qobj::{
    EpochKek, QOBJ_COMPACT_HEADER_BYTES, QOBJ_HEADER_BYTES, QOBJ_TRAILER_BYTES, QobjConfig,
    QobjError, QobjHeader, QobjStreamWriter, QobjTrailer, decrypt_physical_blocks_for_range,
    open_bytes_with_fdek, seal_bytes, seal_bytes_with_epoch,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use zeroize::Zeroizing;

pub use cache::{CachedQobjHeader, EncryptedBlockCache, ZeroizingHeaderCache};
#[cfg(feature = "s3-gateway")]
pub use s3_gateway::{
    AuthenticatedCaller, PqcSignatureAuth, S3AuthRequest, S3GatewayAuth, s3_router,
    s3_router_with_auth,
};

#[derive(Debug, Error)]
pub enum PqcStoreError {
    #[error("QOBJ error: {0}")]
    Qobj(#[from] QobjError),
    #[error("object_store error: {0}")]
    ObjectStore(#[from] object_store::Error),
    #[error("vault or ephemeral cache key is locked/zeroized (fail-closed)")]
    VaultLocked,
    #[error("key epoch {} has been revoked (fail-closed)", hex::encode(.key_epoch_id))]
    EpochRevoked { key_epoch_id: [u8; 32] },
    #[error("no EpochKek registered for key epoch {}", hex::encode(.key_epoch_id))]
    EpochKeyMissing { key_epoch_id: [u8; 32] },
}

pub type Result<T> = std::result::Result<T, PqcStoreError>;

/// Outcome of resolving an [`EpochKek`] for a given `(key_epoch_id, object_path)`.
pub enum EpochKeyLookup {
    /// Epoch key is active and authorized for this object.
    Found(Box<EpochKek>),
    /// Epoch or share grant was explicitly revoked — fail closed (`HTTP 410 Gone` in S3 gateway).
    Revoked,
    /// No key is currently loaded for this epoch (e.g., unknown or purged on tenant shred).
    NotFound,
}

/// Pluggable multi-epoch / multi-recipient [`EpochKek`] resolver for [`PqcObjectStore`].
///
/// Enables $O(1)$ range reads across historical rotated epochs and zero-copy multi-recipient
/// shares while enforcing instant fail-closed revocation without re-encrypting ciphertext.
pub trait EpochKeyResolver: Send + Sync {
    /// Resolve the [`EpochKek`] for `key_epoch_id` and logical `object_path`.
    fn resolve_epoch(&self, key_epoch_id: &[u8; 32], object_path: &str) -> EpochKeyLookup;

    /// Resolve the [`EpochKek`] for `key_epoch_id`, `object_path`, and an optional zero-copy
    /// multi-recipient caller (`recipient_id`, e.g. from `x-pqc-recipient-id` in S3 gateway).
    ///
    /// Defaults to [`Self::resolve_epoch`] when recipient-scoped grants are not used.
    fn resolve_epoch_for_recipient(
        &self,
        key_epoch_id: &[u8; 32],
        object_path: &str,
        recipient_id: Option<&str>,
    ) -> EpochKeyLookup {
        let _ = recipient_id;
        self.resolve_epoch(key_epoch_id, object_path)
    }
}

/// Thread-safe in-memory multi-epoch & multi-recipient keyring implementing [`EpochKeyResolver`].
///
/// Supports monotonic global epoch revocation (`revoke_epoch`), per-recipient share revocation
/// (`revoke_recipient_epoch` → `HTTP 410 Gone` for the revoked recipient while other recipients
/// reading the same zero-copy ciphertext continue uninterrupted), and full tenant shred
/// (`clear_all`).
#[derive(Default)]
pub struct InMemoryEpochKeyRing {
    epochs: RwLock<HashMap<[u8; 32], EpochKek>>,
    revoked: RwLock<HashSet<[u8; 32]>>,
    recipient_epochs: RwLock<HashMap<(String, [u8; 32]), EpochKek>>,
    revoked_recipients: RwLock<HashSet<(String, [u8; 32])>>,
}

impl fmt::Debug for InMemoryEpochKeyRing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InMemoryEpochKeyRing")
            .field("active_epochs", &self.epochs.read().len())
            .field("revoked_epochs", &self.revoked.read().len())
            .field("recipient_grants", &self.recipient_epochs.read().len())
            .field(
                "revoked_recipient_grants",
                &self.revoked_recipients.read().len(),
            )
            .finish()
    }
}

impl InMemoryEpochKeyRing {
    /// Create an empty multi-epoch keyring.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a multi-epoch keyring pre-populated with `epochs`.
    pub fn with_epochs(epochs: impl IntoIterator<Item = EpochKek>) -> Self {
        let mut map = HashMap::new();
        for ek in epochs {
            map.insert(ek.key_epoch_id, ek);
        }
        Self {
            epochs: RwLock::new(map),
            revoked: RwLock::new(HashSet::new()),
            recipient_epochs: RwLock::new(HashMap::new()),
            revoked_recipients: RwLock::new(HashSet::new()),
        }
    }

    /// Register an active [`EpochKek`]. Returns `false` and refuses insertion if that
    /// `key_epoch_id` was already revoked (monotonic fail-closed revocation).
    pub fn insert_epoch(&self, epoch: EpochKek) -> bool {
        if self.revoked.read().contains(&epoch.key_epoch_id) {
            return false;
        }
        self.epochs.write().insert(epoch.key_epoch_id, epoch);
        true
    }

    /// Register a recipient-scoped zero-copy [`EpochKek`] grant (e.g. unwrapped from a
    /// [`pqc_qobj::WrappedEpochKek`]). Fails closed (`false`) if either the global epoch or the
    /// `(recipient_id, key_epoch_id)` pair was previously revoked.
    pub fn insert_recipient_epoch(&self, recipient_id: impl Into<String>, epoch: EpochKek) -> bool {
        let recipient_id = recipient_id.into();
        if self.revoked.read().contains(&epoch.key_epoch_id)
            || self
                .revoked_recipients
                .read()
                .contains(&(recipient_id.clone(), epoch.key_epoch_id))
        {
            return false;
        }
        self.recipient_epochs
            .write()
            .insert((recipient_id, epoch.key_epoch_id), epoch);
        true
    }

    /// Immediately revoke `key_epoch_id` globally: drops & zeroizes its in-RAM [`EpochKek`] and
    /// records the epoch as revoked so all subsequent reads fail closed with
    /// [`PqcStoreError::EpochRevoked`].
    pub fn revoke_epoch(&self, key_epoch_id: [u8; 32]) -> bool {
        let existed = self.epochs.write().remove(&key_epoch_id).is_some();
        self.recipient_epochs
            .write()
            .retain(|(_, eid), _| *eid != key_epoch_id);
        self.revoked.write().insert(key_epoch_id);
        existed
    }

    /// Immediately revoke a single recipient's grant for `key_epoch_id` without disrupting other
    /// recipients sharing the same zero-copy `QOBJ v2` ciphertext.
    pub fn revoke_recipient_epoch(&self, recipient_id: &str, key_epoch_id: [u8; 32]) -> bool {
        let key = (recipient_id.to_string(), key_epoch_id);
        let existed = self.recipient_epochs.write().remove(&key).is_some();
        self.revoked_recipients.write().insert(key);
        existed
    }

    /// Check whether `key_epoch_id` has been globally revoked.
    pub fn is_revoked(&self, key_epoch_id: &[u8; 32]) -> bool {
        self.revoked.read().contains(key_epoch_id)
    }

    /// Check whether `(recipient_id, key_epoch_id)` has been revoked.
    pub fn is_recipient_revoked(&self, recipient_id: &str, key_epoch_id: &[u8; 32]) -> bool {
        self.revoked.read().contains(key_epoch_id)
            || self
                .revoked_recipients
                .read()
                .contains(&(recipient_id.to_string(), *key_epoch_id))
    }

    /// Drop & zeroize all loaded [`EpochKek`]s in RAM (for cryptographic tenant shred).
    pub fn clear_all(&self) {
        self.epochs.write().clear();
        self.recipient_epochs.write().clear();
    }

    /// Number of active loaded epochs.
    pub fn len(&self) -> usize {
        self.epochs.read().len()
    }

    /// Returns `true` if no active epochs are currently loaded.
    pub fn is_empty(&self) -> bool {
        self.epochs.read().is_empty()
    }
}

impl EpochKeyResolver for InMemoryEpochKeyRing {
    fn resolve_epoch(&self, key_epoch_id: &[u8; 32], _object_path: &str) -> EpochKeyLookup {
        if self.revoked.read().contains(key_epoch_id) {
            return EpochKeyLookup::Revoked;
        }
        match self.epochs.read().get(key_epoch_id) {
            Some(ek) => EpochKeyLookup::Found(Box::new(ek.clone())),
            None => EpochKeyLookup::NotFound,
        }
    }

    fn resolve_epoch_for_recipient(
        &self,
        key_epoch_id: &[u8; 32],
        object_path: &str,
        recipient_id: Option<&str>,
    ) -> EpochKeyLookup {
        let Some(rid) = recipient_id else {
            return self.resolve_epoch(key_epoch_id, object_path);
        };
        if self.revoked.read().contains(key_epoch_id) {
            return EpochKeyLookup::Revoked;
        }
        let key = (rid.to_string(), *key_epoch_id);
        if self.revoked_recipients.read().contains(&key) {
            return EpochKeyLookup::Revoked;
        }
        match self.recipient_epochs.read().get(&key) {
            Some(ek) => EpochKeyLookup::Found(Box::new(ek.clone())),
            None => EpochKeyLookup::NotFound,
        }
    }
}

/// High-level storage profile selecting optimal `QOBJ v1 / v2` defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StoreProfile {
    /// Deterministic ledger storage: `16 KiB` blocks, zero padding.
    Ledger,
    /// Real-time graph/vector/OLAP data lake (`HelixDB` / `SlateDB`): `64 KiB` uncompressed blocks + coarse DP tiers.
    DataLake,
    /// High-throughput streaming data lake (Kafka / Redpanda / Flink / Iceberg): HW `AES-256-GCM`, `64 KiB` blocks, zero padding.
    StreamingHighThroughput,
    /// Cloud Drive / Mail files: `64 KiB` blocks, LZ4 compress-before-encrypt, coarse DP size tiers.
    Drive,
    /// Seekable media/archives: `64 KiB` uncompressed blocks + coarse DP size tiers.
    DriveStreamable,
}

impl StoreProfile {
    pub fn to_qobj_config(self, key_epoch_id: [u8; 32]) -> QobjConfig {
        match self {
            Self::Ledger => QobjConfig::chain_ledger(key_epoch_id),
            Self::DataLake => QobjConfig::data_lake(key_epoch_id),
            Self::StreamingHighThroughput => QobjConfig::streaming_high_throughput(key_epoch_id),
            Self::Drive => QobjConfig::drive_file(key_epoch_id),
            Self::DriveStreamable => QobjConfig::drive_streamable(key_epoch_id),
        }
    }
}

/// Configuration for [`PqcObjectStore`].
#[derive(Clone, Debug)]
pub struct PqcStoreConfig {
    pub qobj: QobjConfig,
    /// Maximum number of unlocked `(QobjHeader, FDEK)` entries kept in `Zeroizing` RAM LRU.
    pub header_cache_capacity: usize,
}

impl PqcStoreConfig {
    pub fn for_profile(profile: StoreProfile, key_epoch_id: [u8; 32]) -> Self {
        Self {
            qobj: profile.to_qobj_config(key_epoch_id),
            header_cache_capacity: 4096,
        }
    }

    /// Hx4FS file objects: `AES-256-GCM`, uncompressed `64 KiB` blocks, coarse padding.
    ///
    /// This stays off [`StoreProfile`] so existing exhaustive matches keep compiling on `0.2.5`.
    pub fn hx4fs_file(key_epoch_id: [u8; 32]) -> Self {
        Self {
            qobj: QobjConfig::hx4fs_file(key_epoch_id),
            header_cache_capacity: 4096,
        }
    }
}

fn to_os_err(
    store: &'static str,
    err: impl std::error::Error + Send + Sync + 'static,
) -> object_store::Error {
    object_store::Error::Generic {
        store,
        source: Box::new(err),
    }
}

/// Pure Post-Quantum `object_store::ObjectStore` wrapper sealing every object in `QOBJ v1 / v2`.
pub struct PqcObjectStore {
    inner: Arc<dyn ObjectStore>,
    kem_keypair: Arc<RwLock<Option<MlKem1024Keypair>>>,
    epoch_kek: Arc<RwLock<Option<EpochKek>>>,
    epoch_resolver: Arc<RwLock<Option<Arc<dyn EpochKeyResolver>>>>,
    config: PqcStoreConfig,
    header_cache: Arc<ZeroizingHeaderCache>,
}

impl fmt::Debug for PqcObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PqcObjectStore")
            .field("inner", &self.inner)
            .field("config", &self.config)
            .finish()
    }
}

impl fmt::Display for PqcObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PqcObjectStore(QOBJ-v1/v2 over {})", self.inner)
    }
}

impl PqcObjectStore {
    /// Wrap an underlying `ObjectStore` with Pure-PQ `QOBJ v1 / v2` encryption.
    pub fn new(
        inner: Arc<dyn ObjectStore>,
        kem_keypair: MlKem1024Keypair,
        config: PqcStoreConfig,
    ) -> Result<Self> {
        config.qobj.validate()?;
        let cap = config.header_cache_capacity;
        Ok(Self {
            inner,
            kem_keypair: Arc::new(RwLock::new(Some(kem_keypair))),
            epoch_kek: Arc::new(RwLock::new(None)),
            epoch_resolver: Arc::new(RwLock::new(None)),
            config,
            header_cache: Arc::new(ZeroizingHeaderCache::new(cap)),
        })
    }

    /// Enable the high-IOPS `QOBJ v2` [`EpochKek`] fast-path (`192 B` compact header, < 1 µs KDF).
    pub fn with_epoch_kek(self, epoch_kek: EpochKek) -> Self {
        *self.epoch_kek.write() = Some(epoch_kek);
        self
    }

    /// Install a pluggable multi-epoch / multi-recipient [`EpochKeyResolver`] for reading and
    /// authorizing writes across active, historical, and zero-copy shared epochs.
    ///
    /// When installed, the resolver is the sole authoritative source of epoch liveness for **both**
    /// reads and writes (including the active write [`EpochKek`]): revoking an epoch or calling
    /// [`InMemoryEpochKeyRing::clear_all`] immediately blocks reads and writes under that epoch.
    pub fn with_epoch_resolver(self, resolver: Arc<dyn EpochKeyResolver>) -> Self {
        *self.epoch_resolver.write() = Some(resolver);
        self
    }

    /// Replace or clear the runtime [`EpochKeyResolver`], clearing the header cache so stale
    /// FDEKs from prior epochs cannot linger in RAM.
    pub fn set_epoch_resolver(&self, resolver: Option<Arc<dyn EpochKeyResolver>>) {
        self.header_cache.clear_and_zeroize();
        *self.epoch_resolver.write() = resolver;
    }

    /// Rotate or install an active write [`EpochKek`] at runtime.
    pub fn set_epoch_kek(&self, epoch_kek: Option<EpochKek>) {
        *self.epoch_kek.write() = epoch_kek;
    }

    /// Clear & zeroize all cached `(QobjHeader, FDEK)` entries in RAM immediately (e.g., on
    /// epoch revocation or tenant crypto-shred).
    pub fn invalidate_header_cache(&self) {
        self.header_cache.clear_and_zeroize();
    }

    pub fn inner_store(&self) -> &Arc<dyn ObjectStore> {
        &self.inner
    }

    pub fn config(&self) -> &PqcStoreConfig {
        &self.config
    }

    /// Fail-closed lock & zeroize all in-RAM `ML-KEM-1024` secret keys, `EpochKek`, resolver
    /// reference, and cached FDEKs.
    pub fn lock_and_zeroize(&self) {
        self.header_cache.clear_and_zeroize();
        *self.epoch_kek.write() = None;
        *self.epoch_resolver.write() = None;
        *self.kem_keypair.write() = None;
    }

    pub fn is_locked(&self) -> bool {
        self.kem_keypair.read().is_none()
    }

    /// Validate that the active write [`EpochKek`] (if configured) is still live in the
    /// authoritative [`EpochKeyResolver`]. Fails closed with [`PqcStoreError::EpochRevoked`] or
    /// [`PqcStoreError::EpochKeyMissing`] so writes can never seal unreadable ciphertext under a
    /// revoked or cleared active key.
    fn resolve_active_epoch_for_write(
        &self,
        location: &Path,
    ) -> object_store::Result<Option<EpochKek>> {
        let active_opt = self.epoch_kek.read().clone();
        let Some(active) = active_opt else {
            return Ok(None);
        };
        if let Some(resolver) = self.epoch_resolver.read().as_ref().cloned() {
            match resolver.resolve_epoch(&active.key_epoch_id, location.as_ref()) {
                EpochKeyLookup::Found(ek) => Ok(Some(*ek)),
                EpochKeyLookup::Revoked => {
                    self.header_cache.invalidate_path_prefix(location.as_ref());
                    Err(to_os_err(
                        "PqcObjectStore",
                        PqcStoreError::EpochRevoked {
                            key_epoch_id: active.key_epoch_id,
                        },
                    ))
                }
                EpochKeyLookup::NotFound => {
                    self.header_cache.invalidate_path_prefix(location.as_ref());
                    Err(to_os_err(
                        "PqcObjectStore",
                        PqcStoreError::EpochKeyMissing {
                            key_epoch_id: active.key_epoch_id,
                        },
                    ))
                }
            }
        } else {
            Ok(Some(active))
        }
    }

    fn seal_for_path(
        &self,
        location: &Path,
        plaintext: &[u8],
    ) -> object_store::Result<(QobjHeader, Vec<u8>)> {
        if let Some(ek) = self.resolve_active_epoch_for_write(location)? {
            return seal_bytes_with_epoch(&ek, location.as_ref(), plaintext, &self.config.qobj)
                .map_err(|e| to_os_err("PqcObjectStore", e));
        }
        let guard = self.kem_keypair.read();
        let kp = guard
            .as_ref()
            .ok_or_else(|| to_os_err("PqcObjectStore", PqcStoreError::VaultLocked))?;
        let pk = kp.public_key();
        seal_bytes(&pk, location.as_ref(), plaintext, &self.config.qobj)
            .map_err(|e| to_os_err("PqcObjectStore", e))
    }

    fn resolve_epoch_for_read(
        &self,
        key_epoch_id: &[u8; 32],
        location: &Path,
        recipient_id: Option<&str>,
    ) -> object_store::Result<EpochKek> {
        if let Some(resolver) = self.epoch_resolver.read().as_ref().cloned() {
            match resolver.resolve_epoch_for_recipient(
                key_epoch_id,
                location.as_ref(),
                recipient_id,
            ) {
                EpochKeyLookup::Found(ek) => return Ok(*ek),
                EpochKeyLookup::Revoked => {
                    if recipient_id.is_none() {
                        self.header_cache.invalidate_path_prefix(location.as_ref());
                    }
                    return Err(to_os_err(
                        "PqcObjectStore",
                        PqcStoreError::EpochRevoked {
                            key_epoch_id: *key_epoch_id,
                        },
                    ));
                }
                EpochKeyLookup::NotFound => {
                    // Resolver is authoritative: NEVER fall back to `self.epoch_kek` on NotFound,
                    // otherwise `InMemoryEpochKeyRing::clear_all()` would still allow reads under
                    // the active write key.
                    if recipient_id.is_none() {
                        self.header_cache.invalidate_path_prefix(location.as_ref());
                    }
                    return Err(to_os_err(
                        "PqcObjectStore",
                        PqcStoreError::EpochKeyMissing {
                            key_epoch_id: *key_epoch_id,
                        },
                    ));
                }
            }
        }
        if recipient_id.is_some() {
            return Err(to_os_err(
                "PqcObjectStore",
                PqcStoreError::EpochKeyMissing {
                    key_epoch_id: *key_epoch_id,
                },
            ));
        }
        let ek_guard = self.epoch_kek.read();
        let ek = ek_guard
            .as_ref()
            .ok_or_else(|| to_os_err("PqcObjectStore", PqcStoreError::VaultLocked))?;
        if ek.key_epoch_id != *key_epoch_id {
            return Err(to_os_err(
                "PqcObjectStore",
                PqcStoreError::EpochKeyMissing {
                    key_epoch_id: *key_epoch_id,
                },
            ));
        }
        Ok(ek.clone())
    }

    fn cached_header_if_valid(
        &self,
        cache_key: &str,
        location: &Path,
        recipient_id: Option<&str>,
    ) -> object_store::Result<Option<CachedQobjHeader>> {
        let Some(cached) = self.header_cache.get(cache_key) else {
            return Ok(None);
        };
        if cached.header.is_epoch_kek() {
            // Re-validate epoch & recipient liveness on every cache hit so revoked/shredded
            // epochs or revoked recipients NEVER serve bytes from a warm FDEK cache entry.
            self.resolve_epoch_for_read(&cached.header.key_epoch_id, location, recipient_id)?;
        } else {
            if recipient_id.is_some() {
                return Err(to_os_err(
                    "PqcObjectStore",
                    PqcStoreError::EpochKeyMissing {
                        key_epoch_id: cached.header.key_epoch_id,
                    },
                ));
            }
            if self.kem_keypair.read().is_none() {
                self.header_cache.invalidate_path_prefix(location.as_ref());
                return Err(to_os_err("PqcObjectStore", PqcStoreError::VaultLocked));
            }
        }
        Ok(Some(cached))
    }

    fn unlock_header(
        &self,
        header: &QobjHeader,
        location: &Path,
        recipient_id: Option<&str>,
    ) -> object_store::Result<Zeroizing<[u8; 32]>> {
        if header.is_epoch_kek() {
            let ek = self.resolve_epoch_for_read(&header.key_epoch_id, location, recipient_id)?;
            header
                .verify_and_unlock_with_epoch(&ek, location.as_ref())
                .map_err(|e| to_os_err("PqcObjectStore", e))
        } else {
            if recipient_id.is_some() {
                return Err(to_os_err(
                    "PqcObjectStore",
                    PqcStoreError::EpochKeyMissing {
                        key_epoch_id: header.key_epoch_id,
                    },
                ));
            }
            let guard = self.kem_keypair.read();
            let kp = guard
                .as_ref()
                .ok_or_else(|| to_os_err("PqcObjectStore", PqcStoreError::VaultLocked))?;
            header
                .verify_and_unlock(kp, location.as_ref())
                .map_err(|e| to_os_err("PqcObjectStore", e))
        }
    }

    fn make_cache_key(location: &Path, meta: &ObjectMeta) -> String {
        match &meta.e_tag {
            Some(etag) => format!("{}@{etag}", location.as_ref()),
            None => format!(
                "{}@{}",
                location.as_ref(),
                meta.last_modified.timestamp_nanos_opt().unwrap_or(0)
            ),
        }
    }

    /// Fetch and unlock the `QOBJ` header (and trailer if streaming) with `ZeroizingHeaderCache`.
    async fn load_and_unlock_header(
        &self,
        location: &Path,
        if_match: Option<&str>,
        recipient_id: Option<&str>,
    ) -> object_store::Result<(CachedQobjHeader, ObjectMeta)> {
        let phys_meta = self.inner.head(location).await?;
        if let Some(expected_etag) = if_match
            && phys_meta.e_tag.as_deref() != Some(expected_etag)
        {
            return Err(object_store::Error::Precondition {
                path: location.to_string(),
                source: "ETag mismatch on conditional read".into(),
            });
        }

        let cache_key = Self::make_cache_key(location, &phys_meta);
        if let Some(cached) = self.cached_header_if_valid(&cache_key, location, recipient_id)? {
            let mut logical_meta = phys_meta;
            logical_meta.size = cached.header.plaintext_len;
            return Ok((cached, logical_meta));
        }

        let fetch_len = (phys_meta.size).min(QOBJ_HEADER_BYTES as u64);
        if fetch_len < QOBJ_COMPACT_HEADER_BYTES as u64 {
            return Err(to_os_err(
                "PqcObjectStore",
                QobjError::InvalidFormat("object smaller than compact QOBJ header".into()),
            ));
        }
        let hdr_bytes = self.inner.get_range(location, 0..fetch_len).await?;
        let mut header =
            QobjHeader::parse_unverified(&hdr_bytes).map_err(|e| to_os_err("PqcObjectStore", e))?;
        let fdek = self.unlock_header(&header, location, recipient_id)?;

        if header.is_streaming_trailer() {
            if phys_meta.size < header.header_bytes() as u64 + QOBJ_TRAILER_BYTES as u64 {
                return Err(to_os_err(
                    "PqcObjectStore",
                    QobjError::TamperDetected("streaming QOBJ truncated before trailer".into()),
                ));
            }
            let trailer_start = phys_meta.size - QOBJ_TRAILER_BYTES as u64;
            let trailer_bytes = self
                .inner
                .get_range(location, trailer_start..phys_meta.size)
                .await?;
            let trailer = QobjTrailer::parse_and_verify(&trailer_bytes, &fdek)
                .map_err(|e| to_os_err("PqcObjectStore", e))?;
            header.apply_trailer(&trailer);
        }

        let cached = CachedQobjHeader { header, fdek };
        self.header_cache.put(cache_key, cached.clone());

        let mut logical_meta = phys_meta;
        logical_meta.size = cached.header.plaintext_len;
        Ok((cached, logical_meta))
    }

    /// Execute a zero-copy full, `HEAD`, or `Range` read scoped to an optional multi-recipient
    /// caller (`recipient_id`). Enforces per-recipient grant lookup and immediate fail-closed
    /// revocation (`PqcStoreError::EpochRevoked` → `HTTP 410 Gone`).
    pub async fn get_opts_for_recipient(
        &self,
        location: &Path,
        options: GetOptions,
        recipient_id: Option<&str>,
    ) -> object_store::Result<GetResult> {
        if options.range.is_none() && !options.head {
            let inner_res = self.inner.get_opts(location, options).await?;
            let phys_meta = inner_res.meta.clone();
            let full_raw = inner_res.bytes().await?;

            let mut header = QobjHeader::parse_unverified(&full_raw)
                .map_err(|e| to_os_err("PqcObjectStore", e))?;
            let cache_key = Self::make_cache_key(location, &phys_meta);
            let fdek = if let Some(cached) =
                self.cached_header_if_valid(&cache_key, location, recipient_id)?
            {
                cached.fdek
            } else {
                self.unlock_header(&header, location, recipient_id)?
            };

            let pt = open_bytes_with_fdek(&mut header, &fdek, &full_raw)
                .map_err(|e| to_os_err("PqcObjectStore", e))?;
            let len = pt.len() as u64;

            self.header_cache.put(
                cache_key,
                CachedQobjHeader {
                    header: header.clone(),
                    fdek,
                },
            );

            let mut logical_meta = phys_meta;
            logical_meta.size = len;
            let out = Bytes::from(pt.to_vec());
            return Ok(GetResult {
                payload: GetResultPayload::Stream(Box::pin(futures::stream::once(async move {
                    Ok(out)
                }))),
                meta: logical_meta,
                range: 0..len,
                attributes: Attributes::default(),
                extensions: Default::default(),
            });
        }

        let (cached, logical_meta) = self
            .load_and_unlock_header(location, options.if_match.as_deref(), recipient_id)
            .await?;

        if options.head {
            return Ok(GetResult {
                payload: GetResultPayload::Stream(Box::pin(futures::stream::empty())),
                meta: logical_meta,
                range: 0..0,
                attributes: Attributes::default(),
                extensions: Default::default(),
            });
        }

        let req_range = options.range.expect("range must be Some here");
        let logical_range = Self::resolve_logical_range(&req_range, cached.header.plaintext_len)?;

        if !cached.header.is_lz4_compressed() {
            if logical_range.start == logical_range.end {
                return Ok(GetResult {
                    payload: GetResultPayload::Stream(Box::pin(futures::stream::once(async {
                        Ok(Bytes::new())
                    }))),
                    meta: logical_meta,
                    range: logical_range,
                    attributes: Attributes::default(),
                    extensions: Default::default(),
                });
            }

            let (phys_range, first_blk, last_blk) = cached
                .header
                .physical_range_for_logical(logical_range.clone())
                .map_err(|e| to_os_err("PqcObjectStore", e))?;

            let phys_bytes = self.inner.get_range(location, phys_range).await?;
            let pt = decrypt_physical_blocks_for_range(
                &cached.header,
                &cached.fdek,
                logical_range.clone(),
                first_blk,
                last_blk,
                &phys_bytes,
            )
            .map_err(|e| to_os_err("PqcObjectStore", e))?;

            let out = Bytes::from(pt.to_vec());
            return Ok(GetResult {
                payload: GetResultPayload::Stream(Box::pin(futures::stream::once(async move {
                    Ok(out)
                }))),
                meta: logical_meta,
                range: logical_range,
                attributes: Attributes::default(),
                extensions: Default::default(),
            });
        }

        let full_raw = self.inner.get(location).await?.bytes().await?;
        let mut hdr = cached.header.clone();
        let pt = open_bytes_with_fdek(&mut hdr, &cached.fdek, &full_raw)
            .map_err(|e| to_os_err("PqcObjectStore", e))?;
        let slice =
            Bytes::copy_from_slice(&pt[logical_range.start as usize..logical_range.end as usize]);
        Ok(GetResult {
            payload: GetResultPayload::Stream(Box::pin(futures::stream::once(
                async move { Ok(slice) },
            ))),
            meta: logical_meta,
            range: logical_range,
            attributes: Attributes::default(),
            extensions: Default::default(),
        })
    }

    fn resolve_logical_range(
        range: &GetRange,
        logical_len: u64,
    ) -> object_store::Result<Range<u64>> {
        match range {
            GetRange::Bounded(r) => {
                if r.start > r.end || r.start > logical_len {
                    return Err(to_os_err(
                        "PqcObjectStore",
                        QobjError::RangeOutOfBounds {
                            start: r.start,
                            end: r.end,
                            len: logical_len,
                        },
                    ));
                }
                Ok(r.start..r.end.min(logical_len))
            }
            GetRange::Offset(off) => {
                if *off > logical_len {
                    return Err(to_os_err(
                        "PqcObjectStore",
                        QobjError::RangeOutOfBounds {
                            start: *off,
                            end: logical_len,
                            len: logical_len,
                        },
                    ));
                }
                Ok(*off..logical_len)
            }
            GetRange::Suffix(n) => {
                let start = logical_len.saturating_sub(*n);
                Ok(start..logical_len)
            }
        }
    }
}

/// True $O(\text{BlockSize})$ streaming multipart uploader over `inner.put_multipart_opts()`.
///
/// Never buffers the full object in RAM: each `put_part()` immediately encrypts complete
/// `block_size` chunks (in parallel via `rayon`) and streams them straight to the inner store.
struct QobjMultipartUpload {
    inner_upload: Box<dyn MultipartUpload>,
    writer: Option<QobjStreamWriter>,
    header_cache: Arc<ZeroizingHeaderCache>,
    epoch_resolver: Arc<RwLock<Option<Arc<dyn EpochKeyResolver>>>>,
    write_epoch_id: Option<[u8; 32]>,
    location: Path,
}

impl fmt::Debug for QobjMultipartUpload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QobjMultipartUpload")
            .field("location", &self.location)
            .finish()
    }
}

#[async_trait]
impl MultipartUpload for QobjMultipartUpload {
    fn put_part(&mut self, data: PutPayload) -> UploadPart {
        let Some(writer) = self.writer.as_mut() else {
            return Box::pin(async {
                Err(to_os_err(
                    "PqcObjectStore",
                    QobjError::InvalidInput("multipart upload already completed or aborted".into()),
                ))
            });
        };

        let mut encrypted_wire = Vec::new();
        for chunk in data {
            match writer.write_chunk(&chunk) {
                Ok(bytes) => encrypted_wire.extend_from_slice(&bytes),
                Err(e) => {
                    return Box::pin(async move { Err(to_os_err("PqcObjectStore", e)) });
                }
            }
        }
        if encrypted_wire.is_empty() {
            return Box::pin(async { Ok(()) });
        }
        self.inner_upload
            .put_part(PutPayload::from_bytes(Bytes::from(encrypted_wire)))
    }

    async fn complete(&mut self) -> object_store::Result<PutResult> {
        let writer = self.writer.take().ok_or_else(|| {
            to_os_err(
                "PqcObjectStore",
                QobjError::InvalidInput("multipart upload already completed or aborted".into()),
            )
        })?;
        // Re-verify epoch liveness before committing so a mid-upload revocation/clear_all never
        // publishes unreadable ciphertext.
        if let Some(key_epoch_id) = self.write_epoch_id {
            let resolver = self.epoch_resolver.read().as_ref().cloned();
            if let Some(resolver) = resolver {
                match resolver.resolve_epoch(&key_epoch_id, self.location.as_ref()) {
                    EpochKeyLookup::Found(_) => {}
                    EpochKeyLookup::Revoked => {
                        let _ = self.inner_upload.abort().await;
                        self.header_cache
                            .invalidate_path_prefix(self.location.as_ref());
                        return Err(to_os_err(
                            "PqcObjectStore",
                            PqcStoreError::EpochRevoked { key_epoch_id },
                        ));
                    }
                    EpochKeyLookup::NotFound => {
                        let _ = self.inner_upload.abort().await;
                        self.header_cache
                            .invalidate_path_prefix(self.location.as_ref());
                        return Err(to_os_err(
                            "PqcObjectStore",
                            PqcStoreError::EpochKeyMissing { key_epoch_id },
                        ));
                    }
                }
            }
        }
        let (_final_hdr, tail_bytes) = writer
            .finish()
            .map_err(|e| to_os_err("PqcObjectStore", e))?;
        if !tail_bytes.is_empty() {
            self.inner_upload
                .put_part(PutPayload::from_bytes(Bytes::from(tail_bytes)))
                .await?;
        }
        let res = self.inner_upload.complete().await?;
        self.header_cache
            .invalidate_path_prefix(self.location.as_ref());
        Ok(res)
    }

    async fn abort(&mut self) -> object_store::Result<()> {
        self.writer = None;
        self.inner_upload.abort().await
    }
}

#[async_trait]
impl ObjectStore for PqcObjectStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        let mut plaintext = Vec::with_capacity(payload.content_length());
        for chunk in payload {
            plaintext.extend_from_slice(&chunk);
        }
        let (_hdr, sealed) = self.seal_for_path(location, &plaintext)?;
        let res = self
            .inner
            .put_opts(location, PutPayload::from_bytes(Bytes::from(sealed)), opts)
            .await?;
        self.header_cache.invalidate_path_prefix(location.as_ref());
        Ok(res)
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        let (writer, write_epoch_id) =
            if let Some(ek) = self.resolve_active_epoch_for_write(location)? {
                let id = ek.key_epoch_id;
                let w = QobjStreamWriter::new_with_epoch(&ek, location.as_ref(), &self.config.qobj)
                    .map_err(|e| to_os_err("PqcObjectStore", e))?;
                (w, Some(id))
            } else {
                let guard = self.kem_keypair.read();
                let kp = guard
                    .as_ref()
                    .ok_or_else(|| to_os_err("PqcObjectStore", PqcStoreError::VaultLocked))?;
                let pk = kp.public_key();
                let w = QobjStreamWriter::new_with_pk(&pk, location.as_ref(), &self.config.qobj)
                    .map_err(|e| to_os_err("PqcObjectStore", e))?;
                (w, None)
            };
        let inner_upload = self.inner.put_multipart_opts(location, opts).await?;
        Ok(Box::new(QobjMultipartUpload {
            inner_upload,
            writer: Some(writer),
            header_cache: Arc::clone(&self.header_cache),
            epoch_resolver: Arc::clone(&self.epoch_resolver),
            write_epoch_id,
            location: location.clone(),
        }))
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.get_opts_for_recipient(location, options, None).await
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        let (cached, _meta) = self.load_and_unlock_header(location, None, None).await?;

        if cached.header.is_lz4_compressed() {
            let full_raw = self.inner.get(location).await?.bytes().await?;
            let mut hdr = cached.header.clone();
            let pt = open_bytes_with_fdek(&mut hdr, &cached.fdek, &full_raw)
                .map_err(|e| to_os_err("PqcObjectStore", e))?;
            let mut out = Vec::with_capacity(ranges.len());
            for r in ranges {
                if r.start > r.end || r.end > cached.header.plaintext_len {
                    return Err(to_os_err(
                        "PqcObjectStore",
                        QobjError::RangeOutOfBounds {
                            start: r.start,
                            end: r.end,
                            len: cached.header.plaintext_len,
                        },
                    ));
                }
                out.push(Bytes::copy_from_slice(
                    &pt[r.start as usize..r.end as usize],
                ));
            }
            return Ok(out);
        }

        let mut phys_ranges = Vec::with_capacity(ranges.len());
        let mut block_spans = Vec::with_capacity(ranges.len());
        for r in ranges {
            let (pr, first_blk, last_blk) = cached
                .header
                .physical_range_for_logical(r.clone())
                .map_err(|e| to_os_err("PqcObjectStore", e))?;
            phys_ranges.push(pr);
            block_spans.push((r.clone(), first_blk, last_blk));
        }

        let phys_chunks = self.inner.get_ranges(location, &phys_ranges).await?;
        let mut out = Vec::with_capacity(ranges.len());
        for ((logical_range, first_blk, last_blk), phys_bytes) in
            block_spans.into_iter().zip(phys_chunks)
        {
            let pt = decrypt_physical_blocks_for_range(
                &cached.header,
                &cached.fdek,
                logical_range,
                first_blk,
                last_blk,
                &phys_bytes,
            )
            .map_err(|e| to_os_err("PqcObjectStore", e))?;
            out.push(Bytes::from(pt.to_vec()));
        }
        Ok(out)
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        let header_cache = Arc::clone(&self.header_cache);
        let mapped = locations.map(move |res| {
            if let Ok(ref p) = res {
                header_cache.invalidate_path_prefix(p.as_ref());
            }
            res
        });
        self.inner.delete_stream(Box::pin(mapped))
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        let data = self.get(from).await?.bytes().await?;
        let mode = match options.mode {
            CopyMode::Overwrite => PutMode::Overwrite,
            CopyMode::Create => PutMode::Create,
        };
        let put_opts = PutOptions {
            mode,
            ..Default::default()
        };
        self.put_opts(to, PutPayload::from_bytes(data), put_opts)
            .await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use object_store::memory::InMemory;
    use pqc_kem::fips203::MlKem1024Keypair;
    use rand::rngs::OsRng;

    use super::*;

    #[tokio::test]
    async fn streaming_multipart_1rtt_read_and_epoch_kek() {
        let kp = MlKem1024Keypair::generate(&mut OsRng).unwrap();
        let pk = kp.public_key();
        let epoch_id = [0xEE; 32];
        let epoch = EpochKek::encapsulate(&pk, epoch_id).unwrap();

        let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let cfg = PqcStoreConfig::for_profile(StoreProfile::StreamingHighThroughput, epoch_id);
        let store = PqcObjectStore::new(inner, kp, cfg)
            .unwrap()
            .with_epoch_kek(epoch);

        // 1. Streaming multipart upload (O(BlockSize) RAM — zero full-object buffering!)
        let loc = Path::from("kafka/orders/000001.log");
        let mut mp = store
            .put_multipart_opts(&loc, PutMultipartOptions::default())
            .await
            .unwrap();
        let payload: Vec<u8> = (0..(500 * 1024 + 333)).map(|i| (i % 251) as u8).collect();
        for part in payload.chunks(100_000) {
            mp.put_part(PutPayload::from_bytes(Bytes::copy_from_slice(part)))
                .await
                .unwrap();
        }
        mp.complete().await.unwrap();

        // 2. 1-RTT full object read
        let got = store.get(&loc).await.unwrap().bytes().await.unwrap();
        assert_eq!(got.as_ref(), payload.as_slice());

        // 3. O(1) random-access range read on the streamed object
        let slice = store.get_range(&loc, 150_000..300_000).await.unwrap();
        assert_eq!(slice.as_ref(), &payload[150_000..300_000]);

        // 4. Conditional PutMode::Create fencing
        let manifest = Path::from("iceberg/metadata/v1.metadata.json");
        let create_opts = PutOptions {
            mode: PutMode::Create,
            ..Default::default()
        };
        store
            .put_opts(
                &manifest,
                PutPayload::from_static(b"{}"),
                create_opts.clone(),
            )
            .await
            .unwrap();
        assert!(
            store
                .put_opts(&manifest, PutPayload::from_static(b"{}"), create_opts)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn local_dir_drive_and_hx4fs_file_roundtrip() {
        use futures::TryStreamExt;
        use object_store::local::LocalFileSystem;

        let tmp = tempfile::tempdir().unwrap();
        let epoch_id = [0xD1; 32];
        let epoch = EpochKek::from_raw_kek(epoch_id, [0xD2; 32]);

        std::fs::create_dir_all(tmp.path().join("drive")).unwrap();
        let drive_inner: Arc<dyn ObjectStore> =
            Arc::new(LocalFileSystem::new_with_prefix(tmp.path().join("drive")).unwrap());
        let drive = PqcObjectStore::new(
            drive_inner,
            MlKem1024Keypair::generate(&mut OsRng).unwrap(),
            PqcStoreConfig::for_profile(StoreProfile::Drive, epoch_id),
        )
        .unwrap()
        .with_epoch_kek(EpochKek::from_raw_kek(epoch_id, [0xD2; 32]));

        let drive_loc = Path::from("docs/events.json");
        let drive_plain = br#"{"event":"drive"}"#.repeat(400);
        drive
            .put(
                &drive_loc,
                PutPayload::from_bytes(Bytes::from(drive_plain.clone())),
            )
            .await
            .unwrap();
        let drive_got = drive.get(&drive_loc).await.unwrap().bytes().await.unwrap();
        assert_eq!(drive_got.as_ref(), drive_plain.as_slice());
        let drive_range = drive.get_range(&drive_loc, 10..20).await.unwrap();
        assert_eq!(drive_range.as_ref(), &drive_plain[10..20]);
        let listed: Vec<_> = drive.list(None).try_collect().await.unwrap();
        assert_eq!(listed.len(), 1);
        drive
            .put(
                &drive_loc,
                PutPayload::from_bytes(Bytes::from_static(b"overwrite-drive")),
            )
            .await
            .unwrap();
        let overwritten = drive.get(&drive_loc).await.unwrap().bytes().await.unwrap();
        assert_eq!(overwritten.as_ref(), b"overwrite-drive");

        std::fs::create_dir_all(tmp.path().join("hx4fs")).unwrap();
        let hx_inner: Arc<dyn ObjectStore> =
            Arc::new(LocalFileSystem::new_with_prefix(tmp.path().join("hx4fs")).unwrap());
        let hx = PqcObjectStore::new(
            hx_inner,
            MlKem1024Keypair::generate(&mut OsRng).unwrap(),
            PqcStoreConfig::hx4fs_file(epoch_id),
        )
        .unwrap()
        .with_epoch_kek(epoch);

        let hx_loc = Path::from("obj/big.bin");
        let hx_plain: Vec<u8> = (0..70_000).map(|i| (i % 251) as u8).collect();
        hx.put(
            &hx_loc,
            PutPayload::from_bytes(Bytes::copy_from_slice(&hx_plain)),
        )
        .await
        .unwrap();
        let hx_got = hx.get(&hx_loc).await.unwrap().bytes().await.unwrap();
        assert_eq!(hx_got.as_ref(), hx_plain.as_slice());
        let hx_range = hx.get_range(&hx_loc, 65_530..65_550).await.unwrap();
        assert_eq!(hx_range.as_ref(), &hx_plain[65_530..65_550]);
        let hx_listed: Vec<_> = hx.list(None).try_collect().await.unwrap();
        assert_eq!(hx_listed.len(), 1);

        let create_opts = PutOptions {
            mode: PutMode::Create,
            ..Default::default()
        };
        assert!(
            hx.put_opts(
                &hx_loc,
                PutPayload::from_bytes(Bytes::from_static(b"nope")),
                create_opts,
            )
            .await
            .is_err()
        );
        hx.put(
            &hx_loc,
            PutPayload::from_bytes(Bytes::from_static(b"overwrite-hx4fs")),
        )
        .await
        .unwrap();
        let hx_over = hx.get(&hx_loc).await.unwrap().bytes().await.unwrap();
        assert_eq!(hx_over.as_ref(), b"overwrite-hx4fs");
    }

    #[cfg(feature = "s3-gateway")]
    #[tokio::test]
    async fn s3_gateway_put_range_get_head_list_delete() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let kp = MlKem1024Keypair::generate(&mut OsRng).unwrap();
        let pk = kp.public_key();
        let epoch_id = [0x55; 32];
        let epoch = EpochKek::encapsulate(&pk, epoch_id).unwrap();
        let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let cfg = PqcStoreConfig::for_profile(StoreProfile::StreamingHighThroughput, epoch_id);
        let store = Arc::new(
            PqcObjectStore::new(inner, kp, cfg)
                .unwrap()
                .with_epoch_kek(epoch),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let router = s3_router(Arc::clone(&store));
        let server = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });

        async fn send_http(addr: std::net::SocketAddr, req: &str) -> String {
            let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
            s.write_all(req.as_bytes()).await.unwrap();
            s.flush().await.unwrap();
            let mut resp = String::new();
            s.read_to_string(&mut resp).await.unwrap();
            resp
        }

        // PUT with If-None-Match: *
        let body = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
        let put_req = format!(
            "PUT /lake/events/001.bin HTTP/1.1\r\nHost: localhost\r\nIf-None-Match: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let r1 = send_http(addr, &put_req).await;
        assert!(r1.starts_with("HTTP/1.1 200 OK"), "PUT failed: {r1}");

        // Second conditional PUT must fail with 412 Precondition Failed
        let r2 = send_http(addr, &put_req).await;
        assert!(r2.starts_with("HTTP/1.1 412"), "Expected 412: {r2}");

        // Partial Range GET (bytes=10-19 -> "ABCDEFGHIJ")
        let get_req = "GET /lake/events/001.bin HTTP/1.1\r\nHost: localhost\r\nRange: bytes=10-19\r\nConnection: close\r\n\r\n";
        let r3 = send_http(addr, get_req).await;
        assert!(r3.starts_with("HTTP/1.1 206"), "Expected 206: {r3}");
        assert!(r3.ends_with("ABCDEFGHIJ"), "Range body mismatch: {r3}");

        // ListObjectsV2
        let list_req = "GET /lake?list-type=2&prefix=events/ HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
        let r4 = send_http(addr, list_req).await;
        assert!(r4.starts_with("HTTP/1.1 200 OK"), "LIST failed: {r4}");
        assert!(
            r4.contains("<Key>events/001.bin</Key>"),
            "Missing key in XML: {r4}"
        );

        server.abort();
    }

    #[tokio::test]
    async fn multi_epoch_resolver_rotation_range_reads_and_revocation() {
        let kp = MlKem1024Keypair::generate(&mut OsRng).unwrap();
        let epoch1_id = [0x11; 32];
        let epoch2_id = [0x22; 32];
        let epoch1 = EpochKek::generate_shared(epoch1_id);
        let epoch2 = EpochKek::generate_shared(epoch2_id);

        let keyring = Arc::new(InMemoryEpochKeyRing::with_epochs([
            epoch1.clone(),
            epoch2.clone(),
        ]));
        let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let cfg = PqcStoreConfig::for_profile(StoreProfile::StreamingHighThroughput, epoch1_id);
        let store = PqcObjectStore::new(inner, kp, cfg)
            .unwrap()
            .with_epoch_kek(epoch1)
            .with_epoch_resolver(Arc::clone(&keyring) as Arc<dyn EpochKeyResolver>);

        // Write object 1 under epoch 1
        let p1 = Path::from("tenant/epoch1.parquet");
        let data1: Vec<u8> = (0..(140 * 1024)).map(|i| (i % 251) as u8).collect();
        store
            .put(&p1, PutPayload::from_bytes(Bytes::from(data1.clone())))
            .await
            .unwrap();

        // Rotate active write epoch to epoch 2 and write object 2
        store.set_epoch_kek(Some(epoch2));
        let p2 = Path::from("tenant/epoch2.parquet");
        let data2: Vec<u8> = (0..(90 * 1024)).map(|i| ((i * 3) % 251) as u8).collect();
        store
            .put(&p2, PutPayload::from_bytes(Bytes::from(data2.clone())))
            .await
            .unwrap();

        // Both historical epoch1 and active epoch2 support full GET & O(1) range reads
        let got1 = store.get(&p1).await.unwrap().bytes().await.unwrap();
        assert_eq!(got1.as_ref(), data1.as_slice());
        let range1 = store.get_range(&p1, 65_500..65_600).await.unwrap();
        assert_eq!(range1.as_ref(), &data1[65_500..65_600]);

        let got2 = store.get(&p2).await.unwrap().bytes().await.unwrap();
        assert_eq!(got2.as_ref(), data2.as_slice());
        let range2 = store.get_range(&p2, 10_000..10_500).await.unwrap();
        assert_eq!(range2.as_ref(), &data2[10_000..10_500]);

        // Revoke epoch 1 while header cache is warm -> immediate EpochRevoked on GET, Range & HEAD!
        assert!(keyring.revoke_epoch(epoch1_id));
        assert!(keyring.is_revoked(&epoch1_id));
        // Monotonic revocation: re-inserting revoked epoch must be rejected
        assert!(!keyring.insert_epoch(EpochKek::generate_shared(epoch1_id)));

        let err_get = store.get(&p1).await.unwrap_err();
        let err_range = store.get_range(&p1, 0..16).await.unwrap_err();
        let err_head = store.head(&p1).await.unwrap_err();
        for err in [err_get, err_range, err_head] {
            match err {
                object_store::Error::Generic { source, .. } => {
                    assert!(
                        matches!(
                            source.downcast_ref::<PqcStoreError>(),
                            Some(PqcStoreError::EpochRevoked { key_epoch_id }) if *key_epoch_id == epoch1_id
                        ),
                        "expected EpochRevoked, got {source}"
                    );
                }
                other => panic!("expected Generic(EpochRevoked), got {other}"),
            }
        }

        // Epoch 2 remains unaffected and fully readable
        assert_eq!(
            store.get_range(&p2, 0..32).await.unwrap().as_ref(),
            &data2[0..32]
        );
    }

    #[cfg(feature = "s3-gateway")]
    #[tokio::test]
    async fn s3_gateway_returns_410_gone_on_revoked_epoch() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let kp = MlKem1024Keypair::generate(&mut OsRng).unwrap();
        let epoch_id = [0x88; 32];
        let epoch = EpochKek::generate_shared(epoch_id);
        let keyring = Arc::new(InMemoryEpochKeyRing::with_epochs([epoch.clone()]));
        let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let cfg = PqcStoreConfig::for_profile(StoreProfile::StreamingHighThroughput, epoch_id);
        let store = Arc::new(
            PqcObjectStore::new(inner, kp, cfg)
                .unwrap()
                .with_epoch_kek(epoch)
                .with_epoch_resolver(Arc::clone(&keyring) as Arc<dyn EpochKeyResolver>),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, s3_router(store)).await.unwrap();
        });

        async fn send_http(addr: std::net::SocketAddr, req: &str) -> String {
            let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
            s.write_all(req.as_bytes()).await.unwrap();
            s.flush().await.unwrap();
            let mut resp = String::new();
            s.read_to_string(&mut resp).await.unwrap();
            resp
        }

        let body = "zero-copy-shared-qobj-v2-payload";
        let put_req = format!(
            "PUT /share/table/part-0.parquet HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        assert!(send_http(addr, &put_req).await.starts_with("HTTP/1.1 200"));

        // Warm read succeeds (200 & 206)
        let get_req = "GET /share/table/part-0.parquet HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
        let r_ok = send_http(addr, get_req).await;
        assert!(r_ok.starts_with("HTTP/1.1 200"), "expected 200: {r_ok}");
        assert!(r_ok.ends_with(body));

        let range_req = "GET /share/table/part-0.parquet HTTP/1.1\r\nHost: localhost\r\nRange: bytes=0-8\r\nConnection: close\r\n\r\n";
        let r_206 = send_http(addr, range_req).await;
        assert!(r_206.starts_with("HTTP/1.1 206"), "expected 206: {r_206}");
        assert!(r_206.ends_with("zero-copy"));

        // Revoke epoch -> immediate HTTP 410 Gone on full GET, Range GET, and HEAD
        keyring.revoke_epoch(epoch_id);
        let r_410_get = send_http(addr, get_req).await;
        assert!(
            r_410_get.starts_with("HTTP/1.1 410"),
            "expected 410 Gone on GET: {r_410_get}"
        );
        let r_410_range = send_http(addr, range_req).await;
        assert!(
            r_410_range.starts_with("HTTP/1.1 410"),
            "expected 410 Gone on Range GET: {r_410_range}"
        );
        let head_req = "HEAD /share/table/part-0.parquet HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
        let r_410_head = send_http(addr, head_req).await;
        assert!(
            r_410_head.starts_with("HTTP/1.1 410"),
            "expected 410 Gone on HEAD: {r_410_head}"
        );

        // Also verify S3 PUT under a revoked active key fails closed with 410 Gone
        let put_revoked = format!(
            "PUT /share/table/part-1.parquet HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let r_410_put = send_http(addr, &put_revoked).await;
        assert!(
            r_410_put.starts_with("HTTP/1.1 410"),
            "expected 410 Gone on PUT under revoked active key: {r_410_put}"
        );

        server.abort();
    }

    #[tokio::test]
    async fn clear_all_blocks_reads_and_writes_under_active_key() {
        let kp = MlKem1024Keypair::generate(&mut OsRng).unwrap();
        let epoch_id = [0x66; 32];
        let epoch = EpochKek::generate_shared(epoch_id);
        let keyring = Arc::new(InMemoryEpochKeyRing::with_epochs([epoch.clone()]));
        let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let cfg = PqcStoreConfig::for_profile(StoreProfile::StreamingHighThroughput, epoch_id);
        let store = PqcObjectStore::new(inner, kp, cfg)
            .unwrap()
            .with_epoch_kek(epoch)
            .with_epoch_resolver(Arc::clone(&keyring) as Arc<dyn EpochKeyResolver>);

        let p = Path::from("tenant/active.parquet");
        let data = b"active-epoch-secret-payload".to_vec();
        store
            .put(&p, PutPayload::from_bytes(Bytes::from(data.clone())))
            .await
            .unwrap();

        // Warm cache read succeeds before clear_all
        assert_eq!(
            store.get(&p).await.unwrap().bytes().await.unwrap().as_ref(),
            data.as_slice()
        );
        assert_eq!(store.get_range(&p, 0..6).await.unwrap().as_ref(), b"active");

        // Cryptographic tenant shred via clear_all() MUST immediately block reads & writes
        // under the active key (both warm cache and cold reads!).
        keyring.clear_all();

        let assert_missing = |err: object_store::Error, op: &str| match err {
            object_store::Error::Generic { source, .. } => {
                assert!(
                    matches!(
                        source.downcast_ref::<PqcStoreError>(),
                        Some(PqcStoreError::EpochKeyMissing { key_epoch_id }) if *key_epoch_id == epoch_id
                    ),
                    "expected EpochKeyMissing on {op}, got {source}"
                );
            }
            other => panic!("expected Generic(EpochKeyMissing) on {op}, got {other}"),
        };

        assert_missing(store.get(&p).await.unwrap_err(), "get");
        assert_missing(store.get_range(&p, 0..6).await.unwrap_err(), "get_range");
        assert_missing(
            store.get_ranges(&p, &[0..6, 7..12]).await.unwrap_err(),
            "get_ranges",
        );
        assert_missing(store.head(&p).await.unwrap_err(), "head");
        assert_missing(
            store
                .put(
                    &Path::from("tenant/new_after_clear.parquet"),
                    PutPayload::from_static(b"must-fail"),
                )
                .await
                .unwrap_err(),
            "put",
        );
        assert_missing(
            store
                .put_multipart_opts(
                    &Path::from("tenant/mp_after_clear.parquet"),
                    PutMultipartOptions::default(),
                )
                .await
                .unwrap_err(),
            "put_multipart_opts",
        );
    }

    #[tokio::test]
    async fn revoked_active_key_rejects_put_multipart_and_midstream_complete() {
        let kp = MlKem1024Keypair::generate(&mut OsRng).unwrap();
        let epoch1_id = [0x71; 32];
        let epoch2_id = [0x72; 32];
        let epoch1 = EpochKek::generate_shared(epoch1_id);
        let epoch2 = EpochKek::generate_shared(epoch2_id);
        let keyring = Arc::new(InMemoryEpochKeyRing::with_epochs([epoch1.clone()]));
        let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let cfg = PqcStoreConfig::for_profile(StoreProfile::StreamingHighThroughput, epoch1_id);
        let store = PqcObjectStore::new(Arc::clone(&inner), kp, cfg)
            .unwrap()
            .with_epoch_kek(epoch1)
            .with_epoch_resolver(Arc::clone(&keyring) as Arc<dyn EpochKeyResolver>);

        // Start a multipart upload BEFORE revoking epoch1
        let inflight_path = Path::from("tenant/inflight.bin");
        let mut inflight = store
            .put_multipart_opts(&inflight_path, PutMultipartOptions::default())
            .await
            .unwrap();
        inflight
            .put_part(PutPayload::from_static(b"partial-chunk-before-revoke"))
            .await
            .unwrap();

        // Revoke the active write epoch
        assert!(keyring.revoke_epoch(epoch1_id));

        let assert_revoked = |err: object_store::Error, op: &str| match err {
            object_store::Error::Generic { source, .. } => {
                assert!(
                    matches!(
                        source.downcast_ref::<PqcStoreError>(),
                        Some(PqcStoreError::EpochRevoked { key_epoch_id }) if *key_epoch_id == epoch1_id
                    ),
                    "expected EpochRevoked on {op}, got {source}"
                );
            }
            other => panic!("expected Generic(EpochRevoked) on {op}, got {other}"),
        };

        // 1. Direct put fails closed and writes NOTHING to inner store
        let blocked_path = Path::from("tenant/unreadable.bin");
        assert_revoked(
            store
                .put(&blocked_path, PutPayload::from_static(b"do-not-seal"))
                .await
                .unwrap_err(),
            "put",
        );
        assert!(inner.head(&blocked_path).await.is_err());

        // 2. Starting a new multipart upload fails closed
        assert_revoked(
            store
                .put_multipart_opts(
                    &Path::from("tenant/new_mp.bin"),
                    PutMultipartOptions::default(),
                )
                .await
                .unwrap_err(),
            "put_multipart_opts",
        );

        // 3. Completing the in-flight multipart upload fails closed and aborts inner upload
        assert_revoked(inflight.complete().await.unwrap_err(), "multipart complete");
        assert!(inner.head(&inflight_path).await.is_err());

        // 4. Rotating to a live epoch2 restores writable + readable puts cleanly
        assert!(keyring.insert_epoch(epoch2.clone()));
        store.set_epoch_kek(Some(epoch2));
        let ok_path = Path::from("tenant/epoch2_ok.bin");
        store
            .put(&ok_path, PutPayload::from_static(b"readable-under-epoch2"))
            .await
            .unwrap();
        assert_eq!(
            store
                .get(&ok_path)
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap()
                .as_ref(),
            b"readable-under-epoch2"
        );
    }

    #[cfg(feature = "s3-gateway")]
    #[tokio::test]
    async fn s3_gateway_authenticated_recipient_zero_copy_decrypt_blocks_header_drop_and_spoofing()
    {
        use std::time::{SystemTime, UNIX_EPOCH};

        use http::Method;
        use pqc_sig::fips204::{MlDsa65Keypair, MlDsa87Keypair};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        use crate::s3_gateway::{
            PqcSignatureAuth, s3_router_with_auth, sign_s3_request_ml_dsa_65,
            sign_s3_request_ml_dsa_87,
        };

        let inner = Arc::new(InMemory::new());
        let epoch = EpochKek::generate_shared([0x55u8; 32]);
        let epoch_id = epoch.key_epoch_id;

        let owner_kem = MlKem1024Keypair::generate(&mut rand::rngs::OsRng).unwrap();
        let alice_kem = MlKem1024Keypair::generate(&mut rand::rngs::OsRng).unwrap();
        let bob_kem = MlKem1024Keypair::generate(&mut rand::rngs::OsRng).unwrap();
        let wrapped = epoch
            .wrap_for_recipients(
                &[
                    ("did:rq:alice", &alice_kem.public_key()),
                    ("did:rq:bob", &bob_kem.public_key()),
                ],
                b"share-envelope-aad",
            )
            .unwrap();
        let alice_ek =
            EpochKek::unwrap_from_recipients(&alice_kem, &wrapped, b"share-envelope-aad").unwrap();
        let bob_ek =
            EpochKek::unwrap_from_recipients(&bob_kem, &wrapped, b"share-envelope-aad").unwrap();

        let keyring = Arc::new(InMemoryEpochKeyRing::with_epochs([epoch.clone()]));
        assert!(keyring.insert_recipient_epoch("did:rq:alice", alice_ek));
        assert!(keyring.insert_recipient_epoch("did:rq:bob", bob_ek));

        // Cryptographic ML-DSA-65/87 identities for owner & recipients
        let owner_sig = MlDsa87Keypair::generate(&mut rand::rngs::OsRng).unwrap();
        let alice_sig = MlDsa65Keypair::generate(&mut rand::rngs::OsRng).unwrap();
        let bob_sig = MlDsa87Keypair::generate(&mut rand::rngs::OsRng).unwrap();
        let eve_sig = MlDsa65Keypair::generate(&mut rand::rngs::OsRng).unwrap();

        let auth = Arc::new(PqcSignatureAuth::new(300));
        assert!(auth.register_owner("did:rq:owner", owner_sig.public_key()));
        assert!(auth.register_recipient("did:rq:alice", alice_sig.public_key()));
        assert!(auth.register_recipient("did:rq:bob", bob_sig.public_key()));
        assert!(auth.register_recipient("did:rq:eve", eve_sig.public_key()));

        let store = Arc::new(
            PqcObjectStore::new(
                inner,
                owner_kem,
                PqcStoreConfig::for_profile(StoreProfile::DataLake, epoch_id),
            )
            .unwrap()
            .with_epoch_kek(epoch)
            .with_epoch_resolver(keyring.clone()),
        );

        let app = s3_router_with_auth(store, auth);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        async fn send_http(addr: std::net::SocketAddr, req: &str) -> String {
            let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
            stream.write_all(req.as_bytes()).await.unwrap();
            let mut buf = Vec::new();
            stream.read_to_end(&mut buf).await.unwrap();
            String::from_utf8_lossy(&buf).into_owned()
        }

        fn build_req(
            method: &str,
            path: &str,
            extra_headers: &[(&str, String)],
            body: &str,
        ) -> String {
            let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\n");
            for (k, v) in extra_headers {
                req.push_str(&format!("{k}: {v}\r\n"));
            }
            if !body.is_empty() {
                req.push_str(&format!("Content-Length: {}\r\n", body.len()));
            }
            req.push_str("Connection: close\r\n\r\n");
            req.push_str(body);
            req
        }

        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();

        // Owner uploads the zero-copy QOBJ v2 object with a verified ML-DSA-87 signature
        let body = "multi-recipient-zero-copy-parquet-bytes";
        let owner_put_hdrs = sign_s3_request_ml_dsa_87(
            &owner_sig,
            &Method::PUT,
            "share",
            Some("claims/part-0.parquet"),
            "did:rq:owner",
            now,
            None,
        )
        .unwrap();
        let r_put = send_http(
            addr,
            &build_req("PUT", "/share/claims/part-0.parquet", &owner_put_hdrs, body),
        )
        .await;
        assert!(r_put.starts_with("HTTP/1.1 200"), "PUT failed: {r_put}");

        // Recipients cannot PUT, DELETE, or LIST even with valid signatures (403 Forbidden)
        let bob_put_hdrs = sign_s3_request_ml_dsa_87(
            &bob_sig,
            &Method::PUT,
            "share",
            Some("claims/part-0.parquet"),
            "did:rq:bob",
            now,
            None,
        )
        .unwrap();
        let r_bob_put = send_http(
            addr,
            &build_req("PUT", "/share/claims/part-0.parquet", &bob_put_hdrs, "evil"),
        )
        .await;
        assert!(
            r_bob_put.starts_with("HTTP/1.1 403"),
            "Recipient PUT must be 403: {r_bob_put}"
        );

        // Both Alice and Bob authenticate and decrypt the exact same zero-copy QOBJ v2 object.
        let alice_hdrs = sign_s3_request_ml_dsa_65(
            &alice_sig,
            &Method::GET,
            "share",
            Some("claims/part-0.parquet"),
            "did:rq:alice",
            now,
            None,
        )
        .unwrap();
        let bob_hdrs = sign_s3_request_ml_dsa_87(
            &bob_sig,
            &Method::GET,
            "share",
            Some("claims/part-0.parquet"),
            "did:rq:bob",
            now,
            None,
        )
        .unwrap();
        let eve_hdrs = sign_s3_request_ml_dsa_65(
            &eve_sig,
            &Method::GET,
            "share",
            Some("claims/part-0.parquet"),
            "did:rq:eve",
            now,
            None,
        )
        .unwrap();

        let alice_get = build_req("GET", "/share/claims/part-0.parquet", &alice_hdrs, "");
        let bob_get = build_req("GET", "/share/claims/part-0.parquet", &bob_hdrs, "");
        let eve_get = build_req("GET", "/share/claims/part-0.parquet", &eve_hdrs, "");

        let r_alice = send_http(addr, &alice_get).await;
        assert!(r_alice.starts_with("HTTP/1.1 200") && r_alice.ends_with(body));
        let r_bob = send_http(addr, &bob_get).await;
        assert!(r_bob.starts_with("HTTP/1.1 200") && r_bob.ends_with(body));
        let r_eve = send_http(addr, &eve_get).await;
        assert!(
            r_eve.starts_with("HTTP/1.1 403"),
            "expected 403 for ungranted Eve: {r_eve}"
        );

        // Revoke ONLY Alice -> Alice gets immediate HTTP 410 Gone, while Bob stays 200 OK!
        assert!(keyring.revoke_recipient_epoch("did:rq:alice", epoch_id));
        let r_alice_revoked = send_http(addr, &alice_get).await;
        assert!(
            r_alice_revoked.starts_with("HTTP/1.1 410"),
            "expected 410 Gone for revoked Alice: {r_alice_revoked}"
        );

        // Attack A: Revoked Alice drops x-pqc-recipient-id / auth headers -> MUST be 401 (no owner fallback!)
        let dropped_hdr_get = build_req("GET", "/share/claims/part-0.parquet", &[], "");
        let r_dropped = send_http(addr, &dropped_hdr_get).await;
        assert!(
            r_dropped.starts_with("HTTP/1.1 401"),
            "Dropping recipient header must return 401 Unauthorized: {r_dropped}"
        );

        // Attack B: Revoked Alice spoofs Bob's ID without Bob's signing key -> MUST be 401!
        let spoof_no_sig = build_req(
            "GET",
            "/share/claims/part-0.parquet",
            &[("x-pqc-recipient-id", "did:rq:bob".to_string())],
            "",
        );
        let r_spoof_no_sig = send_http(addr, &spoof_no_sig).await;
        assert!(
            r_spoof_no_sig.starts_with("HTTP/1.1 401"),
            "Unsigned spoofed x-pqc-recipient-id must return 401: {r_spoof_no_sig}"
        );

        // Attack C: Revoked Alice signs a request claiming Bob's ID using Alice's own key -> MUST be 401!
        let alice_spoofing_bob = sign_s3_request_ml_dsa_65(
            &alice_sig,
            &Method::GET,
            "share",
            Some("claims/part-0.parquet"),
            "did:rq:bob",
            now,
            None,
        )
        .unwrap();
        let r_spoof_sig = send_http(
            addr,
            &build_req(
                "GET",
                "/share/claims/part-0.parquet",
                &alice_spoofing_bob,
                "",
            ),
        )
        .await;
        assert!(
            r_spoof_sig.starts_with("HTTP/1.1 401"),
            "Alice signing under Bob's recipient ID must return 401: {r_spoof_sig}"
        );

        // Attack D: Expired timestamp fails closed -> 401!
        let expired_bob = sign_s3_request_ml_dsa_87(
            &bob_sig,
            &Method::GET,
            "share",
            Some("claims/part-0.parquet"),
            "did:rq:bob",
            now.saturating_sub(3600),
            None,
        )
        .unwrap();
        let r_expired = send_http(
            addr,
            &build_req("GET", "/share/claims/part-0.parquet", &expired_bob, ""),
        )
        .await;
        assert!(
            r_expired.starts_with("HTTP/1.1 401"),
            "Expired signature must return 401: {r_expired}"
        );

        // Legitimate Bob still reads cleanly (200 OK)
        let r_bob_still_ok = send_http(addr, &bob_get).await;
        assert!(
            r_bob_still_ok.starts_with("HTTP/1.1 200") && r_bob_still_ok.ends_with(body),
            "Bob must remain unaffected when Alice is revoked: {r_bob_still_ok}"
        );

        server.abort();
    }
}
