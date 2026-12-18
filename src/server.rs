//! An OpenAI-compatible HTTP API over the scheduler, on std only.
//!
//! One thread per connection; every request goes through the same bounded
//! queue and the same runtime as the CLI, so the API adds no second path
//! whose behaviour could drift. Endpoints:
//!
//! - `GET  /v1/models` — the loaded model, OpenAI list shape;
//! - `POST /v1/chat/completions` — non-streaming chat completion;
//! - `GET  /stats` — the scheduler's measurements, this engine's extension.
//!
//! Unsupported paths answer 404 with a JSON error body; a full queue
//! answers 429 so clients can back off instead of hanging.

use crate::json::{parse as json_parse, Json};
use crate::scheduler::{Request, Scheduler, SubmitError};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

pub struct Server {
    sched: Arc<Scheduler>,
    model_id: String,
}

/// One parsed HTTP request: method, path, and body.
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub body: String,
}

/// Parse the head of one HTTP/1.1 request from the bytes read so far.
/// Returns the request and how many bytes of `buf` it consumed, or None
/// when the headers are not complete yet.
pub fn parse_request(buf: &[u8]) -> Option<(HttpRequest, usize)> {
    let header_end = find_subslice(buf, b"\r\n\r\n")? + 4;
    let head = std::str::from_utf8(&buf[..header_end]).ok()?;
    let mut lines = head.split("\r\n");
    let request_line = lines.next()?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();

    let mut content_length = 0usize;
    for line in lines {
        let mut kv = line.splitn(2, ':');
        let name = kv.next().unwrap_or("").trim().to_ascii_lowercase();
        let value = kv.next().unwrap_or("").trim();
        if name == "content-length" {
            content_length = value.parse().unwrap_or(0);
        }
    }

    let total = header_end + content_length;
    if buf.len() < total {
        return None;
    }
    let body = String::from_utf8_lossy(&buf[header_end..total]).into_owned();
    Some((
        HttpRequest {
            method,
            path,
            body,
        },
        total,
    ))
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|w| w == needle)
}

impl Server {
    pub fn new(sched: Arc<Scheduler>, model_id: String) -> Self {
        Self { sched, model_id }
    }

    /// Accept connections until the listener fails. One thread per
    /// connection; requests are queued, never run on connection threads.
    pub fn serve(self, listener: TcpListener) -> ! {
        for stream in listener.incoming() {
            let Ok(stream) = stream else { continue };
            let sched = Arc::clone(&self.sched);
            let model_id = self.model_id.clone();
            std::thread::Builder::new()
                .name("stratum-conn".into())
                .spawn(move || handle_connection(stream, &sched, &model_id))
                .ok();
        }
        unreachable!("listener.incoming() never returns None")
    }
}

fn handle_connection(mut stream: TcpStream, sched: &Scheduler, model_id: &str) {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let parsed = loop {
        match stream.read(&mut chunk) {
            Ok(0) => return,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(_) => return,
        }
        if let Some(parsed) = parse_request(&buf) {
            break parsed;
        }
        if buf.len() > 1 << 20 {
            let _ = write_response(&mut stream, 413, &error_body("request too large"));
            return;
        }
    };
    let (req, _) = parsed;

    let (status, body) = route(sched, model_id, &req);
    let _ = write_response(&mut stream, status, &body);
}

fn route(sched: &Scheduler, model_id: &str, req: &HttpRequest) -> (u16, String) {
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/v1/models") => (200, models_body(model_id)),
        ("GET", "/stats") => (200, stats_body(sched)),
        ("POST", "/v1/chat/completions") => chat_completions(sched, model_id, &req.body),
        _ => (
            404,
            error_body(&format!("no route for {} {}", req.method, req.path)),
        ),
    }
}

fn models_body(model_id: &str) -> String {
    Json::Obj(
        [
            (
                "object".into(),
                Json::Str("list".into()),
            ),
            (
                "data".into(),
                Json::Arr(vec![Json::Obj(
                    [
                        ("id".into(), Json::Str(model_id.into())),
                        ("object".into(), Json::Str("model".into())),
                        ("owned_by".into(), Json::Str("stratum".into())),
                    ]
                    .into_iter()
                    .collect(),
                )]),
            ),
        ]
        .into_iter()
        .collect(),
    )
    .to_string()
}

fn stats_body(sched: &Scheduler) -> String {
    let s = sched.stats();
    Json::Obj(
        [
            ("submitted".into(), Json::Num(s.submitted as f64)),
            ("completed".into(), Json::Num(s.completed as f64)),
            ("failed".into(), Json::Num(s.failed as f64)),
            (
                "tokens_generated".into(),
                Json::Num(s.tokens_generated as f64),
            ),
            ("tokens_per_second".into(), Json::Num(s.tokens_per_second())),
            (
                "mean_queue_wait_ms".into(),
                Json::Num(s.mean_queue_wait_ms()),
            ),
        ]
        .into_iter()
        .collect(),
    )
    .to_string()
}

fn chat_completions(sched: &Scheduler, model_id: &str, body: &str) -> (u16, String) {
    let parsed = match json_parse(body) {
        Ok(v) => v,
        Err(e) => return (400, error_body(&format!("invalid JSON: {e}"))),
    };
    let Some(messages) = parsed.get("messages").and_then(|m| m.as_arr()) else {
        return (400, error_body("messages array is required"));
    };
    if messages.is_empty() {
        return (400, error_body("messages array is empty"));
    }
    let max_tokens = parsed
        .get("max_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(32)
        .min(4096) as usize;
    let prompt = build_prompt(messages);

    let request = Request {
        prompt,
        max_tokens,
        cancel: Arc::new(std::sync::atomic::AtomicBool::new(false)),
    };
    let rx = match sched.submit(request) {
        Ok(rx) => rx,
        Err(SubmitError::Full) => {
            return (429, error_body("request queue is full; retry shortly"))
        }
        Err(SubmitError::Closed) => return (503, error_body("engine is shutting down")),
    };
    match rx.recv() {
        Ok(Ok(reply)) => {
            let created = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let id = format!("chatcmpl-{}", created);
            let response = Json::Obj([
                ("id".into(), Json::Str(id)),
                ("object".into(), Json::Str("chat.completion".into())),
                ("created".into(), Json::Num(created as f64)),
                ("model".into(), Json::Str(model_id.into())),
                (
                    "choices".into(),
                    Json::Arr(vec![Json::Obj(
                        [
                            ("index".into(), Json::Num(0.0)),
                            (
                                "message".into(),
                                Json::Obj(
                                    [
                                        ("role".into(), Json::Str("assistant".into())),
                                        ("content".into(), Json::Str(reply.text)),
                                    ]
                                    .into_iter()
                                    .collect(),
                                ),
                            ),
                            ("finish_reason".into(), Json::Str("stop".into())),
                        ]
                        .into_iter()
                        .collect(),
                    )]),
                ),
                (
                    "usage".into(),
                    Json::Obj(
                        [
                            (
                                "prompt_tokens".into(),
                                Json::Num(reply.prompt_tokens as f64),
                            ),
                            (
                                "completion_tokens".into(),
                                Json::Num(reply.completion_tokens as f64),
                            ),
                            (
                                "total_tokens".into(),
                                Json::Num((reply.prompt_tokens + reply.completion_tokens) as f64),
                            ),
                        ]
                        .into_iter()
                        .collect(),
                    ),
                ),
            ]
            .into_iter()
            .collect());
            (200, response.to_string())
        }
        Ok(Err(e)) => (500, error_body(&format!("generation failed: {e}"))),
        Err(_) => (503, error_body("engine dropped the request")),
    }
}

/// Flatten the chat into the plain-text prompt the runtime was built for:
/// one "role: content" line per message, ending at the assistant turn.
fn build_prompt(messages: &[Json]) -> String {
    let mut lines = Vec::new();
    for m in messages {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        let content = m.get("content").and_then(|c| c.as_str()).unwrap_or("");
        lines.push(format!("{role}: {content}"));
    }
    lines.push("assistant:".into());
    lines.join("\n")
}

fn error_body(message: &str) -> String {
    Json::Obj(
        [(
            "error".into(),
            Json::Obj(
                [("message".into(), Json::Str(message.into()))]
                    .into_iter()
                    .collect(),
            ),
        )]
        .into_iter()
        .collect(),
    )
    .to_string()
}

fn write_response(stream: &mut TcpStream, status: u16, body: &str) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Unknown",
    };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_request_line_headers_and_body() {
        let raw = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: 7\r\n\r\n{\"a\":1}";
        let (req, used) = parse_request(raw).unwrap();
        assert_eq!(used, raw.len());
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/v1/chat/completions");
        assert_eq!(req.body, "{\"a\":1}");
    }

    #[test]
    fn incomplete_head_returns_none() {
        let raw = b"POST /x HTTP/1.1\r\nContent-Length: 5\r\n\r\nab";
        assert!(parse_request(raw).is_none());
        let raw = b"POST /x HTTP/1.1\r\nContent-Len";
        assert!(parse_request(raw).is_none());
    }

    #[test]
    fn builds_prompt_from_messages() {
        let msgs = json_parse(
            r#"[{"role":"system","content":"be kind"},{"role":"user","content":"hi"}]"#,
        )
        .unwrap();
        let arr = msgs.as_arr().unwrap();
        let prompt = build_prompt(arr);
        assert_eq!(prompt, "system: be kind\nuser: hi\nassistant:");
    }

    #[test]
    fn error_bodies_are_json() {
        let v = json_parse(&error_body("queue is full")).unwrap();
        assert_eq!(
            v.get("error").unwrap().get("message").unwrap().as_str().unwrap(),
            "queue is full"
        );
    }
}
