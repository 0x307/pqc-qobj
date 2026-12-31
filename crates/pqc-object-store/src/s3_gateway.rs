//! S3-Equivalent HTTP/2 Gateway over [`PqcObjectStore`].
//!
//! Exposes a zero-copy S3-compatible REST surface (`PutObject` with `If-None-Match: *` atomic
//! create fencing, `GetObject` with HTTP `Range: bytes=start-end` → `206 Partial Content`,
//! `HeadObject`, `DeleteObject`, and `ListObjectsV2` XML) so Kafka Tiered Storage, Redpanda,
//! Apache Flink, Iceberg, Trino, and DuckDB can adopt `pqc-qobj` as a drop-in PQ object store.
//!
//! ## Security Model: Single-Tenant vs. Authenticated Multi-Recipient Mode
//!
//! - [`s3_router`] serves **single-tenant owner traffic** only (e.g., behind a loopback or
//!   upstream-authenticated reverse proxy). It **never** trusts client-supplied
//!   `x-pqc-recipient-id` headers.
//! - [`s3_router_with_auth`] enforces a fail-closed [`S3GatewayAuth`] verifier on **every**
//!   request (`GET`, `HEAD`, `PUT`, `DELETE`, `LIST`). Callers presenting an unauthenticated,
//!   missing, spoofed, or expired credential are immediately rejected (`HTTP 401 Unauthorized`).
//!   Verified [`AuthenticatedCaller::Recipient`] callers are strictly read-only (`GET`/`HEAD`)
//!   and can **only** decrypt objects for which their authenticated `recipient_id` holds an active
//!   grant — dropping or spoofing headers can never fall back to the owner's epoch key or another
//!   recipient's grant.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::{
    Router,
    body::Bytes,
    extract::{Path as AxumPath, Query, State},
    http::{HeaderMap, HeaderValue, Method, StatusCode, header},
    response::{IntoResponse, Response},
    routing::get,
};
use futures::StreamExt;
use object_store::path::Path as ObjPath;
use object_store::{
    GetOptions, GetRange, ObjectStore, ObjectStoreExt, PutMode, PutOptions, PutPayload,
};
use parking_lot::RwLock;
use pqc_sig::fips204::{MlDsa65Keypair, MlDsa87Keypair};
use pqc_sig::{SigAlgorithm, SigPublicKey, Signature};

use crate::PqcObjectStore;

/// FIPS 204 domain-separation context for [`PqcSignatureAuth`] request signatures.
pub const S3_AUTH_CONTEXT: &[u8] = b"pqc-object-store-s3-auth-v1";

/// HTTP header carrying the claimed caller or recipient identifier (must be bound by a valid
/// cryptographic signature in [`PqcSignatureAuth`]).
pub const HEADER_CALLER_ID: &str = "x-pqc-caller-id";

/// Alias HTTP header for recipient-scoped calls (validated identically to [`HEADER_CALLER_ID`];
/// if both headers are present and disagree, authentication fails closed with `401`).
pub const HEADER_RECIPIENT_ID: &str = "x-pqc-recipient-id";

/// HTTP header carrying the Unix timestamp (seconds) bound into the request signature.
pub const HEADER_AUTH_TIMESTAMP: &str = "x-pqc-timestamp";

/// HTTP header carrying the lowercase/uppercase hex-encoded FIPS 204 `ML-DSA-65` or `ML-DSA-87`
/// signature over [`build_auth_signing_payload`].
pub const HEADER_AUTH_SIGNATURE: &str = "x-pqc-signature";

/// Cryptographically verified caller identity returned by [`S3GatewayAuth::authenticate`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AuthenticatedCaller {
    /// Vault owner with full read/write/list/delete permissions under the owner's epochs.
    Owner,
    /// Verified read-only recipient strictly scoped to `recipient_id`.
    ///
    /// Never falls back to global/owner epochs and is forbidden from `PUT`, `DELETE`, or `LIST`.
    Recipient { recipient_id: String },
}

/// Request metadata inspected by [`S3GatewayAuth::authenticate`].
#[derive(Clone, Debug)]
pub struct S3AuthRequest<'a> {
    pub method: &'a Method,
    pub bucket: &'a str,
    pub key: Option<&'a str>,
    pub headers: &'a HeaderMap,
}

/// Pluggable fail-closed authenticator for [`s3_router_with_auth`].
///
/// Implementations must verify cryptographic proof of caller identity (e.g., [`PqcSignatureAuth`]
/// `ML-DSA-65/87` request signatures, mTLS peer identity, or signed session tokens) and must
/// never trust raw client-supplied identity headers.
pub trait S3GatewayAuth: Send + Sync {
    fn authenticate(&self, req: &S3AuthRequest<'_>) -> Result<AuthenticatedCaller, StatusCode>;
}

/// Build the canonical byte transcript signed by [`PqcSignatureAuth`] callers.
///
/// Binds the HTTP method, bucket, key, caller identifier, Unix timestamp, and optional `Range`
/// header under FIPS 204 context [`S3_AUTH_CONTEXT`].
pub fn build_auth_signing_payload(
    method: &Method,
    bucket: &str,
    key: Option<&str>,
    caller_id: &str,
    timestamp: u64,
    range: Option<&str>,
) -> Vec<u8> {
    let bucket_clean = bucket.trim_matches('/');
    let key_clean = key.map(|k| k.trim_start_matches('/')).unwrap_or("");
    let range_clean = range.unwrap_or("").trim();
    format!(
        "{}\n{}\n{}\n{}\n{}\n{}",
        method.as_str(),
        bucket_clean,
        key_clean,
        caller_id.trim(),
        timestamp,
        range_clean
    )
    .into_bytes()
}

/// Sign an S3 gateway request using an `ML-DSA-65` keypair, returning the `(header_name, value)`
/// pairs required by [`PqcSignatureAuth`].
pub fn sign_s3_request_ml_dsa_65(
    keypair: &MlDsa65Keypair,
    method: &Method,
    bucket: &str,
    key: Option<&str>,
    caller_id: &str,
    timestamp: u64,
    range: Option<&str>,
) -> Result<Vec<(&'static str, String)>, pqc_sig::SigError> {
    let payload = build_auth_signing_payload(method, bucket, key, caller_id, timestamp, range);
    let sig = keypair.sign_ctx_deterministic(S3_AUTH_CONTEXT, &payload)?;
    Ok(vec![
        (HEADER_CALLER_ID, caller_id.to_string()),
        (HEADER_AUTH_TIMESTAMP, timestamp.to_string()),
        (HEADER_AUTH_SIGNATURE, hex::encode(sig.as_bytes())),
    ])
}

/// Sign an S3 gateway request using an `ML-DSA-87` (`CNSA-2.0-STRICT`) keypair, returning the
/// `(header_name, value)` pairs required by [`PqcSignatureAuth`].
pub fn sign_s3_request_ml_dsa_87(
    keypair: &MlDsa87Keypair,
    method: &Method,
    bucket: &str,
    key: Option<&str>,
    caller_id: &str,
    timestamp: u64,
    range: Option<&str>,
) -> Result<Vec<(&'static str, String)>, pqc_sig::SigError> {
    let payload = build_auth_signing_payload(method, bucket, key, caller_id, timestamp, range);
    let sig = keypair.sign_ctx_deterministic(S3_AUTH_CONTEXT, &payload)?;
    Ok(vec![
        (HEADER_CALLER_ID, caller_id.to_string()),
        (HEADER_AUTH_TIMESTAMP, timestamp.to_string()),
        (HEADER_AUTH_SIGNATURE, hex::encode(sig.as_bytes())),
    ])
}

/// Built-in Pure Post-Quantum (`ML-DSA-65` / `ML-DSA-87`) request-signature authenticator for
/// [`s3_router_with_auth`].
///
/// Every request must present a valid FIPS 204 signature over [`build_auth_signing_payload`]
/// using a registered owner or recipient public key within `max_clock_skew_secs`. Dropping
/// identity headers, replaying expired timestamps, or claiming another recipient's ID without
/// their signing key fails closed with `HTTP 401 Unauthorized`.
pub struct PqcSignatureAuth {
    owners: RwLock<HashMap<String, SigPublicKey>>,
    recipients: RwLock<HashMap<String, SigPublicKey>>,
    max_clock_skew_secs: u64,
}

impl Default for PqcSignatureAuth {
    fn default() -> Self {
        Self::new(300)
    }
}

impl PqcSignatureAuth {
    /// Create a new [`PqcSignatureAuth`] with the given maximum allowed clock skew (in seconds).
    pub fn new(max_clock_skew_secs: u64) -> Self {
        Self {
            owners: RwLock::new(HashMap::new()),
            recipients: RwLock::new(HashMap::new()),
            max_clock_skew_secs,
        }
    }

    /// Register a vault owner's `ML-DSA-65` or `ML-DSA-87` public key.
    ///
    /// Returns `false` if `public_key` is not `ML-DSA-65`/`ML-DSA-87`, `owner_id` is empty, or
    /// `owner_id` is already registered as a recipient.
    pub fn register_owner(&self, owner_id: impl Into<String>, public_key: SigPublicKey) -> bool {
        let owner_id = owner_id.into().trim().to_string();
        if owner_id.is_empty()
            || !matches!(
                public_key.algorithm,
                SigAlgorithm::MlDsa65 | SigAlgorithm::MlDsa87
            )
            || self.recipients.read().contains_key(&owner_id)
        {
            return false;
        }
        self.owners.write().insert(owner_id, public_key);
        true
    }

    /// Register a zero-copy share recipient's `ML-DSA-65` or `ML-DSA-87` public key.
    ///
    /// Returns `false` if `public_key` is not `ML-DSA-65`/`ML-DSA-87`, `recipient_id` is empty,
    /// or `recipient_id` collides with a registered owner ID.
    pub fn register_recipient(
        &self,
        recipient_id: impl Into<String>,
        public_key: SigPublicKey,
    ) -> bool {
        let recipient_id = recipient_id.into().trim().to_string();
        if recipient_id.is_empty()
            || !matches!(
                public_key.algorithm,
                SigAlgorithm::MlDsa65 | SigAlgorithm::MlDsa87
            )
            || self.owners.read().contains_key(&recipient_id)
        {
            return false;
        }
        self.recipients.write().insert(recipient_id, public_key);
        true
    }

    /// Remove a recipient's signing key so future requests fail closed at authentication (`401`).
    pub fn remove_recipient(&self, recipient_id: &str) -> bool {
        self.recipients
            .write()
            .remove(recipient_id.trim())
            .is_some()
    }

    fn verify_pqc_sig(pk: &SigPublicKey, payload: &[u8], sig_bytes: Vec<u8>) -> bool {
        let sig = Signature::new(pk.algorithm, sig_bytes);
        match pk.algorithm {
            SigAlgorithm::MlDsa65 => {
                MlDsa65Keypair::verify_ctx(pk, S3_AUTH_CONTEXT, payload, &sig).is_ok()
            }
            SigAlgorithm::MlDsa87 => {
                MlDsa87Keypair::verify_ctx(pk, S3_AUTH_CONTEXT, payload, &sig).is_ok()
            }
            _ => false,
        }
    }
}

fn extract_claimed_caller_id(headers: &HeaderMap) -> Result<&str, StatusCode> {
    let primary = headers
        .get(HEADER_CALLER_ID)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let alias = headers
        .get(HEADER_RECIPIENT_ID)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    match (primary, alias) {
        (Some(a), Some(b)) if a != b => Err(StatusCode::UNAUTHORIZED),
        (Some(id), _) | (None, Some(id)) => Ok(id),
        (None, None) => Err(StatusCode::UNAUTHORIZED),
    }
}

impl S3GatewayAuth for PqcSignatureAuth {
    fn authenticate(&self, req: &S3AuthRequest<'_>) -> Result<AuthenticatedCaller, StatusCode> {
        let caller_id = extract_claimed_caller_id(req.headers)?;
        let ts_str = req
            .headers
            .get(HEADER_AUTH_TIMESTAMP)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .ok_or(StatusCode::UNAUTHORIZED)?;
        let timestamp: u64 = ts_str.parse().map_err(|_| StatusCode::UNAUTHORIZED)?;

        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?
            .as_secs();
        if now.abs_diff(timestamp) > self.max_clock_skew_secs {
            return Err(StatusCode::UNAUTHORIZED);
        }

        let sig_hex = req
            .headers
            .get(HEADER_AUTH_SIGNATURE)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .ok_or(StatusCode::UNAUTHORIZED)?;
        let sig_bytes = hex::decode(sig_hex).map_err(|_| StatusCode::UNAUTHORIZED)?;

        let range = req.headers.get(header::RANGE).and_then(|v| v.to_str().ok());
        let payload = build_auth_signing_payload(
            req.method, req.bucket, req.key, caller_id, timestamp, range,
        );

        if let Some(owner_pk) = self.owners.read().get(caller_id).cloned() {
            if Self::verify_pqc_sig(&owner_pk, &payload, sig_bytes) {
                return Ok(AuthenticatedCaller::Owner);
            }
            return Err(StatusCode::UNAUTHORIZED);
        }

        if let Some(recip_pk) = self.recipients.read().get(caller_id).cloned() {
            if Self::verify_pqc_sig(&recip_pk, &payload, sig_bytes) {
                return Ok(AuthenticatedCaller::Recipient {
                    recipient_id: caller_id.to_string(),
                });
            }
            return Err(StatusCode::UNAUTHORIZED);
        }

        Err(StatusCode::UNAUTHORIZED)
    }
}

#[derive(Clone)]
struct GatewayState {
    store: Arc<PqcObjectStore>,
    auth: Option<Arc<dyn S3GatewayAuth>>,
}

impl GatewayState {
    fn authenticate(
        &self,
        method: &Method,
        bucket: &str,
        key: Option<&str>,
        headers: &HeaderMap,
    ) -> Result<AuthenticatedCaller, Response> {
        let Some(ref auth) = self.auth else {
            // Single-tenant owner router (`s3_router`): never trusts client recipient headers.
            return Ok(AuthenticatedCaller::Owner);
        };
        let req = S3AuthRequest {
            method,
            bucket,
            key,
            headers,
        };
        auth.authenticate(&req).map_err(|status| {
            let msg = if status == StatusCode::UNAUTHORIZED {
                "Unauthorized"
            } else {
                "AccessDenied"
            };
            (status, msg).into_response()
        })
    }
}

/// Build an Axum [`Router`] exposing single-tenant owner S3-equivalent bucket/object endpoints
/// backed by `store`.
///
/// This router does **not** perform request authentication and ignores any client-supplied
/// `x-pqc-recipient-id` headers. For multi-recipient zero-copy sharing, use
/// [`s3_router_with_auth`] with a cryptographic [`S3GatewayAuth`] verifier (such as
/// [`PqcSignatureAuth`]).
pub fn s3_router(store: Arc<PqcObjectStore>) -> Router {
    build_router(GatewayState { store, auth: None })
}

/// Build an Axum [`Router`] exposing S3-equivalent endpoints guarded by a fail-closed
/// [`S3GatewayAuth`] authenticator.
///
/// Every request must authenticate before touching `store`. Verified recipients are strictly
/// read-only (`GET`/`HEAD`) and bound to their authenticated `recipient_id` (dropping headers or
/// claiming another recipient's ID fails closed with `401 Unauthorized`).
pub fn s3_router_with_auth(store: Arc<PqcObjectStore>, auth: Arc<dyn S3GatewayAuth>) -> Router {
    build_router(GatewayState {
        store,
        auth: Some(auth),
    })
}

fn build_router(state: GatewayState) -> Router {
    Router::new()
        .route("/{bucket}", get(list_objects_v2))
        .route(
            "/{bucket}/{*key}",
            get(get_object)
                .head(head_object)
                .put(put_object)
                .delete(delete_object),
        )
        .with_state(state)
}

fn object_path(bucket: &str, key: &str) -> ObjPath {
    ObjPath::from(format!(
        "{}/{}",
        bucket.trim_matches('/'),
        key.trim_start_matches('/')
    ))
}

fn map_os_err(err: object_store::Error) -> Response {
    match err {
        object_store::Error::NotFound { .. } => {
            (StatusCode::NOT_FOUND, "NoSuchKey").into_response()
        }
        object_store::Error::AlreadyExists { .. } | object_store::Error::Precondition { .. } => {
            (StatusCode::PRECONDITION_FAILED, "PreconditionFailed").into_response()
        }
        object_store::Error::Generic { ref source, .. } => {
            if let Some(pqc_err) = source.downcast_ref::<crate::PqcStoreError>() {
                match pqc_err {
                    crate::PqcStoreError::EpochRevoked { .. } => {
                        return (StatusCode::GONE, "EpochRevoked").into_response();
                    }
                    crate::PqcStoreError::VaultLocked
                    | crate::PqcStoreError::EpochKeyMissing { .. } => {
                        return (StatusCode::FORBIDDEN, "AccessDenied").into_response();
                    }
                    _ => {}
                }
            }
            (StatusCode::INTERNAL_SERVER_ERROR, err.to_string()).into_response()
        }
        other => (StatusCode::INTERNAL_SERVER_ERROR, other.to_string()).into_response(),
    }
}

fn parse_byte_range(hdr: &str) -> Option<GetRange> {
    let spec = hdr.strip_prefix("bytes=")?;
    let (start_s, end_s) = spec.split_once('-')?;
    if start_s.is_empty() {
        let suffix: u64 = end_s.parse().ok()?;
        Some(GetRange::Suffix(suffix))
    } else if end_s.is_empty() {
        let off: u64 = start_s.parse().ok()?;
        Some(GetRange::Offset(off))
    } else {
        let start: u64 = start_s.parse().ok()?;
        let end_incl: u64 = end_s.parse().ok()?;
        Some(GetRange::Bounded(start..end_incl.saturating_add(1)))
    }
}

async fn put_object(
    State(state): State<GatewayState>,
    AxumPath((bucket, key)): AxumPath<(String, String)>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    match state.authenticate(&Method::PUT, &bucket, Some(&key), &headers) {
        Ok(AuthenticatedCaller::Owner) => {}
        Ok(AuthenticatedCaller::Recipient { .. }) => {
            return (StatusCode::FORBIDDEN, "AccessDenied").into_response();
        }
        Err(resp) => return resp,
    }

    let loc = object_path(&bucket, &key);
    let mode = if headers
        .get(header::IF_NONE_MATCH)
        .and_then(|v| v.to_str().ok())
        == Some("*")
    {
        PutMode::Create
    } else {
        PutMode::Overwrite
    };
    let opts = PutOptions {
        mode,
        ..Default::default()
    };
    match state
        .store
        .put_opts(&loc, PutPayload::from_bytes(body), opts)
        .await
    {
        Ok(res) => {
            let mut resp = StatusCode::OK.into_response();
            if let Some(etag) = res.e_tag
                && let Ok(val) = HeaderValue::from_str(&etag)
            {
                resp.headers_mut().insert(header::ETAG, val);
            }
            resp
        }
        Err(e) => map_os_err(e),
    }
}

async fn get_object(
    State(state): State<GatewayState>,
    AxumPath((bucket, key)): AxumPath<(String, String)>,
    headers: HeaderMap,
) -> Response {
    let caller = match state.authenticate(&Method::GET, &bucket, Some(&key), &headers) {
        Ok(c) => c,
        Err(resp) => return resp,
    };
    let recipient_id = match &caller {
        AuthenticatedCaller::Owner => None,
        AuthenticatedCaller::Recipient { recipient_id } => Some(recipient_id.as_str()),
    };

    let loc = object_path(&bucket, &key);
    let req_range = headers
        .get(header::RANGE)
        .and_then(|v| v.to_str().ok())
        .and_then(parse_byte_range);
    let is_partial = req_range.is_some();

    let opts = GetOptions {
        range: req_range,
        ..Default::default()
    };
    match state
        .store
        .get_opts_for_recipient(&loc, opts, recipient_id)
        .await
    {
        Ok(res) => {
            let total_size = res.meta.size;
            let range = res.range.clone();
            let etag = res.meta.e_tag.clone();
            match res.bytes().await {
                Ok(bytes) => {
                    let status = if is_partial {
                        StatusCode::PARTIAL_CONTENT
                    } else {
                        StatusCode::OK
                    };
                    let mut resp = (status, bytes).into_response();
                    if let Some(tag) = etag
                        && let Ok(val) = HeaderValue::from_str(&tag)
                    {
                        resp.headers_mut().insert(header::ETAG, val);
                    }
                    if is_partial && range.end > range.start {
                        let cr = format!("bytes {}-{}/{}", range.start, range.end - 1, total_size);
                        if let Ok(val) = HeaderValue::from_str(&cr) {
                            resp.headers_mut().insert(header::CONTENT_RANGE, val);
                        }
                    }
                    resp
                }
                Err(e) => map_os_err(e),
            }
        }
        Err(e) => map_os_err(e),
    }
}

async fn head_object(
    State(state): State<GatewayState>,
    AxumPath((bucket, key)): AxumPath<(String, String)>,
    headers: HeaderMap,
) -> Response {
    let caller = match state.authenticate(&Method::HEAD, &bucket, Some(&key), &headers) {
        Ok(c) => c,
        Err(resp) => return resp,
    };
    let recipient_id = match &caller {
        AuthenticatedCaller::Owner => None,
        AuthenticatedCaller::Recipient { recipient_id } => Some(recipient_id.as_str()),
    };

    let loc = object_path(&bucket, &key);
    let opts = GetOptions {
        head: true,
        ..Default::default()
    };
    match state
        .store
        .get_opts_for_recipient(&loc, opts, recipient_id)
        .await
    {
        Ok(res) => {
            let mut resp = StatusCode::OK.into_response();
            if let Ok(val) = HeaderValue::from_str(&res.meta.size.to_string()) {
                resp.headers_mut().insert(header::CONTENT_LENGTH, val);
            }
            if let Some(tag) = res.meta.e_tag
                && let Ok(val) = HeaderValue::from_str(&tag)
            {
                resp.headers_mut().insert(header::ETAG, val);
            }
            resp
        }
        Err(e) => map_os_err(e),
    }
}

async fn delete_object(
    State(state): State<GatewayState>,
    AxumPath((bucket, key)): AxumPath<(String, String)>,
    headers: HeaderMap,
) -> Response {
    match state.authenticate(&Method::DELETE, &bucket, Some(&key), &headers) {
        Ok(AuthenticatedCaller::Owner) => {}
        Ok(AuthenticatedCaller::Recipient { .. }) => {
            return (StatusCode::FORBIDDEN, "AccessDenied").into_response();
        }
        Err(resp) => return resp,
    }

    let loc = object_path(&bucket, &key);
    match state.store.delete(&loc).await {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(e) => map_os_err(e),
    }
}

async fn list_objects_v2(
    State(state): State<GatewayState>,
    AxumPath(bucket): AxumPath<String>,
    Query(params): Query<HashMap<String, String>>,
    headers: HeaderMap,
) -> Response {
    match state.authenticate(&Method::GET, &bucket, None, &headers) {
        Ok(AuthenticatedCaller::Owner) => {}
        Ok(AuthenticatedCaller::Recipient { .. }) => {
            return (StatusCode::FORBIDDEN, "AccessDenied").into_response();
        }
        Err(resp) => return resp,
    }

    let bucket_clean = bucket.trim_matches('/');
    let prefix_param = params.get("prefix").map(String::as_str).unwrap_or("");
    let full_prefix = if prefix_param.is_empty() {
        ObjPath::from(bucket_clean)
    } else {
        object_path(bucket_clean, prefix_param)
    };

    let mut stream = state.store.list(Some(&full_prefix));
    let mut contents = String::new();
    let mut count = 0usize;
    let strip = format!("{bucket_clean}/");

    while let Some(item) = stream.next().await {
        match item {
            Ok(meta) => {
                let raw = meta.location.as_ref();
                let rel = raw.strip_prefix(&strip).unwrap_or(raw);
                contents.push_str(&format!(
                    "<Contents><Key>{rel}</Key><Size>{}</Size></Contents>",
                    meta.size
                ));
                count += 1;
            }
            Err(e) => return map_os_err(e),
        }
    }

    let xml = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\
         <ListBucketResult><Name>{bucket_clean}</Name><Prefix>{prefix_param}</Prefix>\
         <KeyCount>{count}</KeyCount><IsTruncated>false</IsTruncated>{contents}</ListBucketResult>"
    );
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/xml")],
        xml,
    )
        .into_response()
}
