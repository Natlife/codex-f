use crate::common::ResponseEvent;
use crate::common::ResponseStream;
use crate::error::ApiError;
use codex_client::ByteStream;
use codex_client::StreamResponse;
use codex_protocol::models::ContentItem;
use codex_protocol::models::ResponseItem;
use codex_protocol::protocol::TokenUsage;
use eventsource_stream::Eventsource;
use futures::StreamExt;
use serde::Deserialize;
use std::sync::Arc;
use std::sync::OnceLock;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio::time::timeout;

pub fn spawn_chat_response_stream(
    stream_response: StreamResponse,
    idle_timeout: Duration,
    telemetry: Option<Arc<dyn SseTelemetry>>,
    turn_state: Option<Arc<OnceLock<String>>>,
) -> ResponseStream {
    if let Some(turn_state) = turn_state.as_ref()
        && let Some(header_value) = stream_response
            .headers
            .get("x-codex-turn-state")
            .and_then(|v| v.to_str().ok())
    {
        let _ = turn_state.set(header_value.to_string());
    }

    let (tx_event, rx_event) = mpsc::channel::<Result<ResponseEvent, ApiError>>(1600);
    tokio::spawn(process_chat_sse(
        stream_response.bytes,
        tx_event,
        idle_timeout,
        telemetry,
    ));

    ResponseStream { rx_event }
}

#[derive(Debug, Deserialize)]
struct ChatCompletionChunk {
    id: Option<String>,
    model: Option<String>,
    choices: Option<Vec<ChatChoice>>,
    /// Present in the last chunk when stream_options.include_usage = true
    usage: Option<ChatUsage>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    delta: ChatDelta,
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatDelta {
    content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ChatToolCallDelta>>,
}

#[derive(Debug, Deserialize)]
struct ChatToolCallDelta {
    index: i64,
    id: Option<String>,
    function: Option<ChatFunctionDelta>,
}

#[derive(Debug, Deserialize)]
struct ChatFunctionDelta {
    #[allow(dead_code)]
    name: Option<String>,
    arguments: Option<String>,
}

/// Token usage reported by the model in the final SSE chunk.
/// Field names match the OpenAI Chat Completions API.
#[derive(Debug, Deserialize)]
struct ChatUsage {
    prompt_tokens: Option<i64>,
    completion_tokens: Option<i64>,
    total_tokens: Option<i64>,
    /// Optional details sub-objects (OpenAI format)
    prompt_tokens_details: Option<ChatPromptTokensDetails>,
    completion_tokens_details: Option<ChatCompletionTokensDetails>,
}

#[derive(Debug, Deserialize)]
struct ChatPromptTokensDetails {
    cached_tokens: Option<i64>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionTokensDetails {
    reasoning_tokens: Option<i64>,
}

impl From<ChatUsage> for TokenUsage {
    fn from(u: ChatUsage) -> Self {
        let input = u.prompt_tokens.unwrap_or(0);
        let output = u.completion_tokens.unwrap_or(0);
        let total = u.total_tokens.unwrap_or(input + output);
        TokenUsage {
            input_tokens: input,
            cached_input_tokens: u
                .prompt_tokens_details
                .and_then(|d| d.cached_tokens)
                .unwrap_or(0),
            output_tokens: output,
            reasoning_output_tokens: u
                .completion_tokens_details
                .and_then(|d| d.reasoning_tokens)
                .unwrap_or(0),
            total_tokens: total,
        }
    }
}

use crate::telemetry::SseTelemetry;
use std::collections::HashMap;
use tokio::time::Instant;

async fn process_chat_sse(
    stream: ByteStream,
    tx_event: mpsc::Sender<Result<ResponseEvent, ApiError>>,
    idle_timeout: Duration,
    telemetry: Option<Arc<dyn SseTelemetry>>,
) {
    let mut stream = stream.eventsource();
    let mut response_id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
    let mut response_id_sent = false;
    let mut full_content = String::new();
    let mut tool_calls_accumulated: HashMap<i64, ChatToolCallAccumulator> = HashMap::new();
    let mut finished = false;
    let mut accumulated_usage: Option<TokenUsage> = None;

    loop {
        let start = Instant::now();
        let response = timeout(idle_timeout, stream.next()).await;
        if let Some(t) = telemetry.as_ref() {
            t.on_sse_poll(&response, start.elapsed());
        }

        let sse = match response {
            Ok(Some(Ok(sse))) => sse,
            Ok(Some(Err(e))) => {
                let _ = tx_event.send(Err(ApiError::Stream(e.to_string()))).await;
                return;
            }
            Ok(None) => break,
            Err(_) => {
                let _ = tx_event
                    .send(Err(ApiError::Stream("idle timeout waiting for SSE".into())))
                    .await;
                return;
            }
        };

        if sse.data == "[DONE]" {
            break;
        }

        let chunk: ChatCompletionChunk = match serde_json::from_str(&sse.data) {
            Ok(c) => c,
            Err(_) => continue,
        };

        // Capture usage from any chunk that includes it (usually the last one).
        if let Some(usage) = chunk.usage {
            accumulated_usage = Some(TokenUsage::from(usage));
        }

        if !response_id_sent {
            if let Some(id) = chunk.id {
                response_id = id;
            }
            let _ = tx_event.send(Ok(ResponseEvent::Created)).await;
            response_id_sent = true;

            if let Some(model) = chunk.model {
                let _ = tx_event.send(Ok(ResponseEvent::ServerModel(model))).await;
            }
        }

        let choices = chunk.choices.unwrap_or_default();
        for choice in choices {
            if let Some(content) = choice.delta.content {
                full_content.push_str(&content);
                let _ = tx_event.send(Ok(ResponseEvent::OutputTextDelta(content))).await;
            }

            if let Some(tool_calls) = choice.delta.tool_calls {
                for tc in tool_calls {
                    let entry = tool_calls_accumulated.entry(tc.index).or_default();
                    if let Some(id) = tc.id {
                        entry.id = id;
                    }
                    if let Some(func) = tc.function {
                        if let Some(name) = func.name {
                            entry.name = name;
                        }
                        if let Some(args) = func.arguments {
                            entry.arguments.push_str(&args);
                            let item_id = if !entry.id.is_empty() {
                                entry.id.clone()
                            } else {
                                format!("call_{}", tc.index)
                            };
                            let _ = tx_event
                                .send(Ok(ResponseEvent::ToolCallInputDelta {
                                    item_id,
                                    call_id: if entry.id.is_empty() {
                                        None
                                    } else {
                                        Some(entry.id.clone())
                                    },
                                    delta: args,
                                }))
                                .await;
                        }
                    }
                }
            }
            if choice.finish_reason.is_some() {
                finished = true;
                break;
            }
        }
        if finished {
            break;
        }
    }

    if !response_id_sent {
        let _ = tx_event.send(Ok(ResponseEvent::Created)).await;
    }

    if !full_content.is_empty() {
        let item = ResponseItem::Message {
            id: Some(response_id.clone()),
            role: "assistant".to_string(),
            content: vec![ContentItem::OutputText {
                text: full_content,
            }],
            end_turn: Some(true),
            phase: None,
        };
        let _ = tx_event.send(Ok(ResponseEvent::OutputItemDone(item))).await;
    }

    for (_, entry) in tool_calls_accumulated.drain() {
        let item = ResponseItem::FunctionCall {
            id: Some(response_id.clone()),
            name: entry.name,
            namespace: None,
            arguments: entry.arguments,
            call_id: entry.id,
        };
        let _ = tx_event.send(Ok(ResponseEvent::OutputItemDone(item))).await;
    }

    let _ = tx_event
        .send(Ok(ResponseEvent::Completed {
            response_id,
            token_usage: accumulated_usage,
        }))
        .await;
}

#[derive(Default)]
struct ChatToolCallAccumulator {
    id: String,
    name: String,
    arguments: String,
}
