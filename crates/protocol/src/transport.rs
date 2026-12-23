//! Pluggable signaling and media transport abstractions.
//!
//! Keeping SDP/ICE signaling behind [`SignalClient`] and peer creation behind
//! shared helpers allows swapping HTTP signaling for WebSocket or WebRTC for
//! QUIC/WebTransport later without rewriting client or server loops.

use crate::signal::{AnswerResponse, OfferRequest};
use anyhow::{Context, Result, bail, ensure};
use std::{future::Future, pin::Pin, sync::Arc};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
    sync::Notify,
};
use webrtc::{
    api::{APIBuilder, setting_engine::SettingEngine},
    data_channel::{RTCDataChannel, data_channel_init::RTCDataChannelInit},
    ice::network_type::NetworkType,
    ice_transport::ice_candidate::RTCIceCandidateInit,
    peer_connection::RTCPeerConnection,
};

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Transport-agnostic client interface for exchanging SDP and ICE candidates.
pub trait SignalClient: Send + Sync {
    fn exchange<'a>(&'a self, offer: &'a OfferRequest) -> BoxFuture<'a, Result<AnswerResponse>>;
}

/// Lightweight HTTP/1.1 JSON signaling client with zero extra TLS/HTTP client crates.
/// Targets local or LAN `http://host:port` servers cleanly.
pub struct HttpSignalClient {
    addr: String,
    host_header: String,
}

impl HttpSignalClient {
    pub fn from_url(url: &str) -> Result<Self> {
        let stripped = url
            .strip_prefix("http://")
            .context("only http:// signaling URLs are supported by HttpSignalClient")?;
        let authority = stripped.split('/').next().unwrap_or(stripped);
        let addr = if authority.contains(':') {
            authority.to_string()
        } else {
            format!("{authority}:80")
        };
        Ok(Self {
            addr,
            host_header: authority.to_string(),
        })
    }
}

impl SignalClient for HttpSignalClient {
    fn exchange<'a>(&'a self, offer: &'a OfferRequest) -> BoxFuture<'a, Result<AnswerResponse>> {
        Box::pin(async move {
            let body = serde_json::to_vec(offer)?;
            let mut stream = TcpStream::connect(&self.addr)
                .await
                .with_context(|| format!("connect signaling server {}", self.addr))?;
            let req = format!(
                "POST /signal/offer HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                self.host_header,
                body.len()
            );
            stream.write_all(req.as_bytes()).await?;
            stream.write_all(&body).await?;
            stream.flush().await?;

            let mut resp = Vec::new();
            stream.read_to_end(&mut resp).await?;
            let split = resp
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
                .context("malformed HTTP response from signaling server")?;
            let head = std::str::from_utf8(&resp[..split])?;
            let status_line = head.lines().next().unwrap_or("");
            if !status_line.contains(" 200 ") {
                let err_body = String::from_utf8_lossy(&resp[split + 4..]);
                bail!("signaling failed ({status_line}): {err_body}");
            }
            let answer: AnswerResponse = serde_json::from_slice(&resp[split + 4..])?;
            Ok(answer)
        })
    }
}

/// Create a WebRTC peer with pre-negotiated data channel 0 (`"frames"`).
/// When `loopback_only` is true, ICE restricts candidates to UDP IPv4 loopback.
pub async fn new_peer(
    loopback_only: bool,
) -> Result<(RTCPeerConnection, Arc<RTCDataChannel>, Arc<Notify>)> {
    let mut settings = SettingEngine::default();
    settings.set_network_types(vec![NetworkType::Udp4]);
    if loopback_only {
        settings.set_include_loopback_candidate(true);
        settings.set_ip_filter(Box::new(|ip| ip.is_loopback()));
    }
    let pc = APIBuilder::new()
        .with_setting_engine(settings)
        .build()
        .new_peer_connection(Default::default())
        .await?;
    let dc = pc
        .create_data_channel(
            "frames",
            Some(RTCDataChannelInit {
                negotiated: Some(0),
                ..Default::default()
            }),
        )
        .await?;
    let opened = Arc::new(Notify::new());
    let signal = opened.clone();
    dc.on_open(Box::new(move || {
        Box::pin(async move { signal.notify_one() })
    }));
    Ok((pc, dc, opened))
}

/// Parse JSON-serialized ICE candidates back into WebRTC candidate structs.
pub fn parse_candidates(raw: &[String]) -> Result<Vec<RTCIceCandidateInit>> {
    let mut out = Vec::with_capacity(raw.len());
    for item in raw {
        ensure!(!item.is_empty(), "empty ICE candidate");
        out.push(serde_json::from_str(item)?);
    }
    Ok(out)
}
