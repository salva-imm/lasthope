//! HTTPS for the web UI when other devices reach it, so their browsers allow
//! the microphone (they only do on a secure page; `localhost` already is one).
//!
//! The certificate is self-signed: made on first use for this machine's names
//! and addresses, kept in her memory beside the access key, and made again
//! when the machine's address changes. Each browser warns about it once;
//! continuing is safe when the fingerprint matches the one printed at start.
//!
//! The same port answers plain `http://` too, with a redirect to `https://`.

use std::io;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use axum::extract::connect_info::Connected;
use axum::serve::{IncomingStream, Listener};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;
use tokio_rustls::rustls::pki_types::pem::PemObject;
use tokio_rustls::rustls::pki_types::{CertificateDer, PrivateKeyDer};
use tokio_rustls::rustls::{ServerConfig, crypto};
use tokio_rustls::server::TlsStream;
use tokio_rustls::TlsAcceptor;

use crate::memory::Memory;

/// How long a client may take to say hello before it is dropped.
const HANDSHAKE: Duration = Duration::from_secs(10);

/// Who is on the other end of a connection (TLS or not).
#[derive(Clone, Copy, Debug)]
pub struct Peer(pub SocketAddr);

impl Connected<IncomingStream<'_, TcpListener>> for Peer {
    fn connect_info(stream: IncomingStream<'_, TcpListener>) -> Self {
        Peer(*stream.remote_addr())
    }
}

impl Connected<IncomingStream<'_, TlsListener>> for Peer {
    fn connect_info(stream: IncomingStream<'_, TlsListener>) -> Self {
        Peer(*stream.remote_addr())
    }
}

/// The certificate in use, for the start-up message.
pub struct Cert {
    pub cert_pem: String,
    key_pem: String,
    /// SHA-256 of the certificate (DER), as browsers show it.
    pub fingerprint: String,
}

/// The names a browser may use for this machine: localhost, its LAN address,
/// and its host name (also as `name.local`, how a Pi is usually reached).
fn names(lan: Option<IpAddr>) -> Vec<String> {
    let mut names = vec!["localhost".to_string(), "127.0.0.1".to_string(), "::1".to_string()];
    if let Some(ip) = lan {
        names.push(ip.to_string());
    }
    if let Some(host) = host_name() {
        let short = host.trim_end_matches(".local").to_string();
        names.push(format!("{short}.local"));
        names.push(short);
    }
    names.dedup();
    names
}

fn host_name() -> Option<String> {
    let out = std::process::Command::new("hostname").output().ok()?;
    let name = String::from_utf8(out.stdout).ok()?.trim().to_lowercase();
    let ok = !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '.');
    ok.then_some(name)
}

/// The kept certificate, or a new one when there is none or it does not
/// cover this machine's current address.
pub async fn cert(memory: &Memory, lan: Option<IpAddr>) -> Result<Cert> {
    let wanted = names(lan);
    let kept = (
        memory.setting("tls_cert").await?,
        memory.setting("tls_key").await?,
        memory.setting("tls_names").await?,
    );
    if let (Some(cert_pem), Some(key_pem), Some(covered)) = kept {
        let covered: Vec<&str> = covered.split(' ').collect();
        if wanted.iter().all(|n| covered.contains(&n.as_str())) {
            let fingerprint = fingerprint(&cert_pem)?;
            return Ok(Cert { cert_pem, key_pem, fingerprint });
        }
    }
    let made = make(&wanted)?;
    memory.set_setting("tls_cert", &made.cert_pem).await?;
    memory.set_setting("tls_key", &made.key_pem).await?;
    memory.set_setting("tls_names", &wanted.join(" ")).await?;
    eprintln!("  · made a new self-signed certificate for {}", wanted.join(", "));
    Ok(made)
}

fn make(names: &[String]) -> Result<Cert> {
    let mut params = rcgen::CertificateParams::new(names.to_vec()).context("certificate names")?;
    params.distinguished_name.push(rcgen::DnType::CommonName, "lasthope");
    params.distinguished_name.push(rcgen::DnType::OrganizationName, "lasthope (self-signed)");
    // ten years: a browser that has accepted it keeps working
    params.not_before = rcgen::date_time_ymd(2025, 1, 1);
    params.not_after = rcgen::date_time_ymd(2035, 1, 1);
    let key = rcgen::KeyPair::generate().context("making a key")?;
    let cert = params.self_signed(&key).context("signing the certificate")?;
    let cert_pem = cert.pem();
    Ok(Cert { fingerprint: fingerprint(&cert_pem)?, cert_pem, key_pem: key.serialize_pem() })
}

fn fingerprint(cert_pem: &str) -> Result<String> {
    let der = CertificateDer::from_pem_slice(cert_pem.as_bytes()).context("reading the certificate")?;
    let hex: Vec<String> = Sha256::digest(der.as_ref()).iter().map(|b| format!("{b:02X}")).collect();
    Ok(hex.join(":"))
}

fn server_config(cert: &Cert) -> Result<ServerConfig> {
    let chain = vec![CertificateDer::from_pem_slice(cert.cert_pem.as_bytes()).context("reading the certificate")?];
    let key = PrivateKeyDer::from_pem_slice(cert.key_pem.as_bytes()).context("reading the key")?;
    let mut config = ServerConfig::builder_with_provider(Arc::new(crypto::ring::default_provider()))
        .with_safe_default_protocol_versions()?
        .with_no_client_auth()
        .with_single_cert(chain, key)
        .context("setting up TLS")?;
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(config)
}

/// Accepts TLS connections; plain HTTP ones get a redirect to https. Each
/// handshake runs on its own task, so a slow client holds up nobody.
pub struct TlsListener {
    ready: mpsc::Receiver<(TlsStream<TcpStream>, SocketAddr)>,
    addr: SocketAddr,
}

impl TlsListener {
    pub fn new(tcp: TcpListener, cert: &Cert) -> Result<Self> {
        let acceptor = TlsAcceptor::from(Arc::new(server_config(cert)?));
        let addr = tcp.local_addr()?;
        let (tx, ready) = mpsc::channel(16);
        tokio::spawn(async move {
            loop {
                let (stream, peer) = match tcp.accept().await {
                    Ok(c) => c,
                    Err(e) => {
                        eprintln!("  ! web UI: {e}");
                        tokio::time::sleep(Duration::from_millis(100)).await;
                        continue;
                    }
                };
                let (acceptor, tx) = (acceptor.clone(), tx.clone());
                tokio::spawn(async move {
                    let _ = tokio::time::timeout(HANDSHAKE, async move {
                        let mut first = [0u8; 1];
                        if stream.peek(&mut first).await.ok()? == 0 {
                            return None;
                        }
                        if first[0] == 0x16 {
                            // a TLS ClientHello
                            let tls = acceptor.accept(stream).await.ok()?;
                            tx.send((tls, peer)).await.ok()
                        } else {
                            redirect(stream).await.ok()
                        }
                    })
                    .await;
                });
            }
        });
        Ok(Self { ready, addr })
    }
}

impl Listener for TlsListener {
    type Io = TlsStream<TcpStream>;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        match self.ready.recv().await {
            Some(c) => c,
            None => std::future::pending().await, // the accepting task is gone
        }
    }

    fn local_addr(&self) -> io::Result<Self::Addr> {
        Ok(self.addr)
    }
}

/// Answer a plain-HTTP request with the same address over https.
async fn redirect(mut stream: TcpStream) -> io::Result<()> {
    let mut buf = vec![0u8; 8192];
    let mut len = 0;
    while len < buf.len() {
        let n = stream.read(&mut buf[len..]).await?;
        if n == 0 {
            break;
        }
        len += n;
        if buf[..len].windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
    }
    let location = https_location(&String::from_utf8_lossy(&buf[..len]));
    let body = "This chamber speaks https.";
    let reply = match location {
        Some(to) => format!(
            "HTTP/1.1 301 Moved Permanently\r\nLocation: {to}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        ),
        None => "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string(),
    };
    stream.write_all(reply.as_bytes()).await?;
    stream.shutdown().await
}

/// `https://<Host><path>` from a raw request head.
fn https_location(head: &str) -> Option<String> {
    let mut lines = head.split("\r\n");
    let path = lines.next()?.split(' ').nth(1).filter(|p| p.starts_with('/'))?;
    let host = lines
        .filter_map(|l| l.split_once(':'))
        .find(|(k, _)| k.trim().eq_ignore_ascii_case("host"))
        .map(|(_, v)| v.trim())?;
    let host_ok = !host.is_empty() && host.chars().all(|c| c.is_ascii_alphanumeric() || "-.:[]".contains(c));
    let path_ok = path.chars().all(|c| c.is_ascii_graphic());
    (host_ok && path_ok).then(|| format!("https://{host}{path}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_made_certificate_loads_and_covers_its_names() {
        let made = make(&names(Some("192.168.1.20".parse().unwrap()))).unwrap();
        assert!(made.cert_pem.starts_with("-----BEGIN CERTIFICATE-----"));
        assert_eq!(made.fingerprint.len(), 32 * 3 - 1);
        server_config(&made).unwrap();
        assert!(names(None).contains(&"localhost".to_string()));
    }

    #[test]
    fn plain_requests_are_sent_to_https() {
        let head = "GET /grimoire?key=abc HTTP/1.1\r\nHost: 192.168.1.20:7700\r\nAccept: */*\r\n\r\n";
        assert_eq!(https_location(head).as_deref(), Some("https://192.168.1.20:7700/grimoire?key=abc"));
        assert_eq!(https_location("GET / HTTP/1.1\r\nhost: pi.local:7700\r\n\r\n").as_deref(), Some("https://pi.local:7700/"));
        assert_eq!(https_location("GET / HTTP/1.1\r\nHost: evil\r\nx\r\n\r\n").as_deref(), Some("https://evil/"));
        assert_eq!(https_location("GET / HTTP/1.1\r\nHost: a b\r\n\r\n"), None);
        assert_eq!(https_location("garbage"), None);
    }
}
