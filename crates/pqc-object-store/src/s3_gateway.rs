//! S3-Equivalent HTTP/2 Gateway over [`PqcObjectStore`].
//!
//! Exposes a zero-copy S3-compatible REST surface (`PutObject` with `If-None-Match: *` atomic
//! create fencing, `GetObject` with HTTP `Range: bytes=start-end` → `206 Partial Content`,
//! `HeadObject`, `DeleteObject`, and `ListObjectsV2` XML) so Kafka Tiered Storage, Redpanda,
//! Apache Flink, Iceberg, Trino, and DuckDB can adopt `pqc-qobj` as a drop-in PQ object store.

use std::collections::HashMap;
use std::sync::Arc;

use axum::{
    Router,
    body::Bytes,
    extract::{Path as AxumPath, Query, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
    routing::get,
};
use futures::StreamExt;
use object_store::path::Path as ObjPath;
use object_store::{
    GetOptions, GetRange, ObjectStore, ObjectStoreExt, PutMode, PutOptions, PutPayload,
};

use crate::PqcObjectStore;

#[derive(Clone)]
struct GatewayState {
    store: Arc<PqcObjectStore>,
}

/// Build an Axum [`Router`] exposing S3-equivalent bucket/object endpoints backed by `store`.
pub fn s3_router(store: Arc<PqcObjectStore>) -> Router {
    let state = GatewayState { store };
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

fn extract_recipient_id(headers: &HeaderMap) -> Option<&str> {
    headers
        .get("x-pqc-recipient-id")
        .or_else(|| headers.get("x-rq-recipient-id"))
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

async fn get_object(
    State(state): State<GatewayState>,
    AxumPath((bucket, key)): AxumPath<(String, String)>,
    headers: HeaderMap,
) -> Response {
    let loc = object_path(&bucket, &key);
    let recipient_id = extract_recipient_id(&headers);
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
    let loc = object_path(&bucket, &key);
    let recipient_id = extract_recipient_id(&headers);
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
) -> Response {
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
) -> Response {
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
