use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Xhigh,
    High,
    Low,
    Off,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Xhigh => "xhigh",
            Self::High => "high",
            Self::Low => "low",
            Self::Off => "off",
        }
    }
}

impl Default for ReasoningEffort {
    fn default() -> Self {
        Self::High
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub name: String,
    pub arguments: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    #[serde(default)]
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }
    pub fn assistant(
        content: impl Into<String>,
        reasoning: Option<String>,
        tool_calls: Vec<ToolCall>,
    ) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
            reasoning_content: reasoning,
            tool_calls,
            tool_call_id: None,
        }
    }
    pub fn tool(content: impl Into<String>, tool_call_id: Option<String>) -> Self {
        Self {
            role: Role::Tool,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSchema {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// Segment of a rendered Qwen4 chat prompt.
/// Control segments are emitted directly as special token IDs; Text segments are encoded with
/// `allow_special = false` (matching Qwen4's anti-injection encoder semantics).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromptSegment {
    Special(&'static str),
    Text(String),
}

pub fn render_tools_xml(tools: &[ToolSchema]) -> String {
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for tool in tools {
        let obj = serde_json::json!({
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            }
        });
        out.push_str(&serde_json::to_string(&obj).expect("tool schema json"));
        out.push('\n');
    }
    out.push_str(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
    );
    out
}

/// Renders messages into anti-injection Qwen4 chat segments matching `llama_qwen4_template.jinja`.
pub fn render_qwen4_segments(
    messages: &[ChatMessage],
    tools: &[ToolSchema],
    effort: ReasoningEffort,
    preserve_thinking: bool,
    add_generation_prompt: bool,
) -> Vec<PromptSegment> {
    let mut segs = Vec::new();
    let push_text = |segs: &mut Vec<PromptSegment>, s: String| {
        if !s.is_empty() {
            segs.push(PromptSegment::Text(s));
        }
    };

    // Mandatory Qwen4 header block
    segs.push(PromptSegment::Special("<|im_start|>"));
    let mut header = format!("system\nReasoning effort is set to {}.", effort.as_str());
    if !tools.is_empty() {
        header.push_str("\n\n");
        header.push_str(&render_tools_xml(tools));
    }
    push_text(&mut segs, header);
    segs.push(PromptSegment::Special("<|im_end|>"));
    push_text(&mut segs, "\n".to_string());

    // Find last user turn index for preserve_thinking=false
    let last_user_idx = messages
        .iter()
        .rposition(|m| m.role == Role::User)
        .map(|i| i as isize)
        .unwrap_or(-1);

    for (idx, msg) in messages.iter().enumerate() {
        match msg.role {
            Role::System | Role::Developer => {
                segs.push(PromptSegment::Special("<|im_start|>"));
                push_text(&mut segs, format!("system\n{}", msg.content));
                segs.push(PromptSegment::Special("<|im_end|>"));
                push_text(&mut segs, "\n".to_string());
            }
            Role::User => {
                segs.push(PromptSegment::Special("<|im_start|>"));
                push_text(&mut segs, format!("user\n{}", msg.content));
                segs.push(PromptSegment::Special("<|im_end|>"));
                push_text(&mut segs, "\n".to_string());
            }
            Role::Assistant => {
                let reasoning = if !preserve_thinking && (idx as isize) < last_user_idx {
                    ""
                } else {
                    msg.reasoning_content
                        .as_deref()
                        .unwrap_or("")
                        .trim()
                };
                let content = msg.content.trim();
                segs.push(PromptSegment::Special("<|im_start|>"));
                push_text(&mut segs, "assistant\n".to_string());
                segs.push(PromptSegment::Special("<think>"));
                push_text(&mut segs, reasoning.to_string());
                segs.push(PromptSegment::Special("</think>"));
                push_text(&mut segs, content.to_string());

                for tc in &msg.tool_calls {
                    segs.push(PromptSegment::Special("<tool_call>"));
                    let mut body = format!("\n<function={}>\n", tc.name);
                    for (arg_name, arg_val) in &tc.arguments {
                        body.push_str(&format!("<parameter={arg_name}>\n"));
                        match arg_val {
                            Value::String(s) => body.push_str(s),
                            other => body.push_str(&serde_json::to_string(other).unwrap()),
                        }
                        body.push_str("\n</parameter>\n");
                    }
                    body.push_str("</function>\n");
                    push_text(&mut segs, body);
                    segs.push(PromptSegment::Special("</tool_call>"));
                }

                segs.push(PromptSegment::Special("<|im_end|>"));
                push_text(&mut segs, "\n".to_string());
            }
            Role::Tool => {
                segs.push(PromptSegment::Special("<|im_start|>"));
                push_text(&mut segs, format!("tool\n{}\n", msg.content));
                segs.push(PromptSegment::Special("<|im_end|>"));
                push_text(&mut segs, "\n".to_string());
            }
        }
    }

    if add_generation_prompt {
        segs.push(PromptSegment::Special("<|im_start|>"));
        push_text(&mut segs, "assistant\n".to_string());
        segs.push(PromptSegment::Special("<think>"));
        if effort == ReasoningEffort::Off {
            segs.push(PromptSegment::Special("</think>"));
        }
    }

    segs
}

/// Flat string form for diagnostics and reference comparison.
pub fn render_qwen4_prompt_string(
    messages: &[ChatMessage],
    tools: &[ToolSchema],
    effort: ReasoningEffort,
    preserve_thinking: bool,
    add_generation_prompt: bool,
) -> String {
    let segs = render_qwen4_segments(
        messages,
        tools,
        effort,
        preserve_thinking,
        add_generation_prompt,
    );
    let mut s = String::new();
    for seg in segs {
        match seg {
            PromptSegment::Special(tok) => s.push_str(tok),
            PromptSegment::Text(t) => s.push_str(&t),
        }
    }
    s
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedAssistantOutput {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub raw: String,
}

/// Parses Qwen4's native `<think>...</think>` + `<tool_call>\n<function=...>` output.
/// Returns an explicit error on malformed `<tool_call>` blocks rather than silently ignoring them.
pub fn parse_qwen4_output(raw: &str, effort: ReasoningEffort) -> Result<ParsedAssistantOutput> {
    let trimmed = raw.strip_suffix("<|im_end|>").unwrap_or(raw);

    // Extract reasoning block (generation prompt already opened `<think>` when effort != Off)
    let (reasoning, after_think) = if effort == ReasoningEffort::Off {
        if let Some(rest) = trimmed.strip_prefix("<think>") {
            if let Some(idx) = rest.find("</think>") {
                (rest[..idx].trim().to_string(), &rest[idx + "</think>".len()..])
            } else {
                (String::new(), trimmed)
            }
        } else {
            (String::new(), trimmed)
        }
    } else {
        let body = trimmed.strip_prefix("<think>").unwrap_or(trimmed);
        if let Some(idx) = body.find("</think>") {
            (body[..idx].trim().to_string(), &body[idx + "</think>".len()..])
        } else if let Some(tc_idx) = body.find("<tool_call>") {
            // Per llama_qwen3_coder_parser.cpp: `<tool_call>` can also close reasoning
            (body[..tc_idx].trim().to_string(), &body[tc_idx..])
        } else {
            // Unclosed think block (e.g., hit max tokens while reasoning)
            (body.trim().to_string(), "")
        }
    };

    // Parse all `<tool_call>...</tool_call>` blocks from `after_think`
    let mut content_parts = Vec::new();
    let mut tool_calls = Vec::new();
    let mut rest = after_think;
    let mut call_seq = 0usize;

    while let Some(start) = rest.find("<tool_call>") {
        let before = &rest[..start];
        if !before.trim().is_empty() {
            content_parts.push(before.trim());
        }
        let after_open = &rest[start + "<tool_call>".len()..];
        let Some(end) = after_open.find("</tool_call>") else {
            bail!("malformed tool call: missing closing </tool_call>");
        };
        let block = after_open[..end].trim();
        let tc = parse_single_tool_call(block, call_seq)?;
        call_seq += 1;
        tool_calls.push(tc);
        rest = &after_open[end + "</tool_call>".len()..];
    }

    if !rest.trim().is_empty() {
        content_parts.push(rest.trim());
    }

    Ok(ParsedAssistantOutput {
        reasoning,
        content: content_parts.join("\n"),
        tool_calls,
        raw: raw.to_string(),
    })
}

fn parse_single_tool_call(block: &str, call_seq: usize) -> Result<ToolCall> {
    let Some(fn_start) = block.find("<function=") else {
        bail!("malformed tool call: missing <function=...> tag");
    };
    let after_fn = &block[fn_start + "<function=".len()..];
    let Some(gt) = after_fn.find('>') else {
        bail!("malformed tool call: unclosed <function= tag");
    };
    let name = after_fn[..gt].trim().to_string();
    if name.is_empty() {
        bail!("malformed tool call: empty function name");
    }
    let body_with_close = &after_fn[gt + 1..];
    let Some(fn_end) = body_with_close.rfind("</function>") else {
        bail!("malformed tool call for '{name}': missing </function>");
    };
    let mut params_str = &body_with_close[..fn_end];
    let mut arguments = Map::new();

    while let Some(p_start) = params_str.find("<parameter=") {
        let after_p = &params_str[p_start + "<parameter=".len()..];
        let Some(p_gt) = after_p.find('>') else {
            bail!("malformed tool call for '{name}': unclosed <parameter= tag");
        };
        let param_name = after_p[..p_gt].trim().to_string();
        let val_start = &after_p[p_gt + 1..];
        // Strip single leading newline per Qwen4 template `<parameter=k>\nvalue\n</parameter>`
        let val_start = val_start.strip_prefix('\n').unwrap_or(val_start);
        let Some(p_end) = val_start.find("</parameter>") else {
            bail!("malformed tool call for '{name}': missing </parameter> for '{param_name}'");
        };
        let raw_val = &val_start[..p_end];
        let raw_val = raw_val.strip_suffix('\n').unwrap_or(raw_val);

        // Type-aware decode: for bash `timeout_s` or numeric/bool/json fields parse JSON when valid,
        // keeping string values exact (never mangling bash commands!).
        let value = if param_name == "command" {
            Value::String(raw_val.to_string())
        } else if let Ok(v) = serde_json::from_str::<Value>(raw_val.trim()) {
            match v {
                Value::Number(_) | Value::Bool(_) | Value::Array(_) | Value::Object(_) | Value::Null => v,
                Value::String(_) => Value::String(raw_val.to_string()),
            }
        } else {
            Value::String(raw_val.to_string())
        };

        arguments.insert(param_name, value);
        params_str = &val_start[p_end + "</parameter>".len()..];
    }

    Ok(ToolCall {
        id: Some(format!("call_{call_seq}")),
        name,
        arguments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_reasoning_and_bash_tool_call() {
        let raw = "Let's check tests.\n</think><tool_call>\n<function=bash>\n<parameter=command>\ncargo test --quiet\n</parameter>\n<parameter=timeout_s>\n60\n</parameter>\n</function>\n</tool_call><|im_end|>";
        let parsed = parse_qwen4_output(raw, ReasoningEffort::High).unwrap();
        assert_eq!(parsed.reasoning, "Let's check tests.");
        assert_eq!(parsed.content, "");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "bash");
        assert_eq!(parsed.tool_calls[0].arguments["command"], "cargo test --quiet");
        assert_eq!(parsed.tool_calls[0].arguments["timeout_s"], 60);
    }

    #[test]
    fn rejects_malformed_tool_call() {
        let raw = "hmm</think><tool_call>\n<function=bash>\n<parameter=command>\nls";
        assert!(parse_qwen4_output(raw, ReasoningEffort::High).is_err());
    }

    #[test]
    fn does_not_execute_prose_resembling_command() {
        let raw = "thinking</think>Run `cargo test` in your shell.";
        let parsed = parse_qwen4_output(raw, ReasoningEffort::High).unwrap();
        assert!(parsed.tool_calls.is_empty());
        assert_eq!(parsed.content, "Run `cargo test` in your shell.");
    }
}
