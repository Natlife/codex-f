use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use codex_protocol::models::{ContentItem, ResponseItem};
use codex_protocol::protocol::SessionSource;
use futures::Stream;
use futures::StreamExt;
use reqwest::header::HeaderMap;
use http;

use crate::auth::SharedAuthProvider;
use crate::common::{ApiChatRequest, ApiChatResponseChunk, ResponseEvent};
use crate::error::ApiError;
use crate::provider::Provider;
use codex_client::{RequestTelemetry, TransportError};
use crate::telemetry::SseTelemetry;

type Result<T> = std::result::Result<T, ApiError>;

pub struct ChatOptions {
    pub conversation_id: String,
    pub session_source: SessionSource,
    pub extra_headers: HeaderMap,
    pub turn_state: Option<String>,
}

pub struct ChatClient {
    transport: Arc<reqwest::Client>,
    provider: Provider,
    auth: SharedAuthProvider,
    request_telemetry: Option<Arc<dyn RequestTelemetry>>,
    sse_telemetry: Option<Arc<dyn SseTelemetry>>,
}

impl ChatClient {
    pub fn new(
        transport: Arc<reqwest::Client>,
        provider: Provider,
        auth: SharedAuthProvider,
    ) -> Self {
        Self {
            transport,
            provider,
            auth,
            request_telemetry: None,
            sse_telemetry: None,
        }
    }

    pub fn with_telemetry(
        mut self,
        request_telemetry: Option<Arc<dyn RequestTelemetry>>,
        sse_telemetry: Option<Arc<dyn SseTelemetry>>,
    ) -> Self {
        self.request_telemetry = request_telemetry;
        self.sse_telemetry = sse_telemetry;
        self
    }

    pub async fn stream_request(
        &self,
        request: ApiChatRequest,
        options: ChatOptions,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<ResponseEvent>> + Send>>> {
        let mut headers = options.extra_headers.clone();
        self.auth.add_auth_headers(&mut headers);

        let url = format!("{}/chat/completions", self.provider.base_url);
        let response = self
            .transport
            .post(&url)
            .headers(headers)
            .json(&request)
            .send()
            .await
            .map_err(to_api_error)?;

        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().await.unwrap_or_default();
            return Err(ApiError::Api {
                status: http::StatusCode::from_u16(status.as_u16()).unwrap_or(http::StatusCode::INTERNAL_SERVER_ERROR),
                message: text,
            });
        }

        let stream = response.bytes_stream().map(|item| {
            item.map_err(to_api_error)
        });

        Ok(Box::pin(ChatResponseStream {
            stream: Box::pin(stream),
            buffer: String::new(),
            response_id: None,
            model: request.model.clone(),
            current_role: None,
            current_tool_calls: Vec::new(),
            current_usage: None,
        }))
    }
}

pub struct ChatResponseStream {
    stream: Pin<Box<dyn Stream<Item = Result<bytes::Bytes>> + Send>>,
    buffer: String,
    response_id: Option<String>,
    model: String,
    current_role: Option<String>,
    current_tool_calls: Vec<PendingToolCall>,
    current_usage: Option<codex_protocol::protocol::TokenUsage>,
}

struct PendingToolCall {
    index: u32,
    id: String,
    name: String,
    arguments: String,
}

impl Stream for ChatResponseStream {
    type Item = Result<ResponseEvent>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        loop {
            if let Some(pos) = self.buffer.find("\n\n") {
                let chunk_str = self.buffer[..pos].to_string();
                self.buffer = self.buffer[pos + 2..].to_string();

                if chunk_str.starts_with("data: ") {
                    let data = &chunk_str[6..];
                    if data == "[DONE]" {
                        let response_id = self.response_id.clone().unwrap_or_default();
                        
                        // If we have tool calls, emit them now
                        if !self.current_tool_calls.is_empty() {
                            let p = self.current_tool_calls.remove(0);

                            return Poll::Ready(Some(Ok(ResponseEvent::OutputItemDone(ResponseItem::FunctionCall {
                                id: Some(p.id.clone()),
                                name: p.name.clone(),
                                arguments: p.arguments.clone(),
                                call_id: p.id.clone(),
                                namespace: None,
                            }))));
                        }

                        return Poll::Ready(Some(Ok(ResponseEvent::Completed {
                            response_id,
                            token_usage: self.current_usage.clone(),
                        })));
                    }
                    match serde_json::from_str::<ApiChatResponseChunk>(data) {
                        Ok(chunk) => {
                            if self.response_id.is_none() {
                                self.response_id = Some(chunk.id.clone());
                            }

                            if let Some(usage) = &chunk.usage {
                                self.current_usage = Some(usage.clone());
                            }

                            if let Some(choice) = chunk.choices.get(0) {
                                if let Some(role) = &choice.delta.role {
                                    self.current_role = Some(role.clone());
                                }

                                if let Some(content) = &choice.delta.content {
                                    return Poll::Ready(Some(Ok(ResponseEvent::OutputTextDelta(content.clone()))));
                                }

                                if let Some(tool_calls) = &choice.delta.tool_calls {
                                    for tc in tool_calls {
                                        if let Some(existing) = self.current_tool_calls.iter_mut().find(|p| p.index == tc.index) {
                                            if let Some(func) = &tc.function {
                                                if let Some(args) = &func.arguments {
                                                    existing.arguments.push_str(args);
                                                }
                                            }
                                        } else {
                                            if let Some(func) = &tc.function {
                                                self.current_tool_calls.push(PendingToolCall {
                                                    index: tc.index,
                                                    id: tc.id.clone().unwrap_or_default(),
                                                    name: func.name.clone().unwrap_or_default(),
                                                    arguments: func.arguments.clone().unwrap_or_default(),
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                            continue;
                        }
                        Err(_) => continue,
                    }
                }
            }

            match self.stream.poll_next_unpin(cx) {
                Poll::Ready(Some(Ok(bytes))) => {
                    self.buffer.push_str(&String::from_utf8_lossy(bytes.as_ref()));
                }
                Poll::Ready(Some(Err(e))) => return Poll::Ready(Some(Err(e))),
                Poll::Ready(None) => return Poll::Ready(None),
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}
fn to_api_error(err: reqwest::Error) -> ApiError {
    if err.is_timeout() {
        ApiError::Transport(TransportError::Timeout)
    } else {
        ApiError::Transport(TransportError::Network(err.to_string()))
    }
}
