# -*- coding: utf-8 -*-
"""多协议互转：OpenAI / Anthropic / Responses / Gemini (v1beta)。

反代统一入口：
  POST /v1/chat/completions          OpenAI Chat Completions
  POST /v1/messages                  Anthropic Messages
  POST /v1/responses                 OpenAI Responses
  POST /v1beta/models/{m}:generateContent        Gemini
  POST /v1beta/models/{m}:streamGenerateContent  Gemini 流式
所有格式都归一化为 OpenAI messages + tools，响应再按目标格式包装。
"""
from __future__ import annotations

import json
import re
import time
import uuid


def detect(path: str) -> str:
    if path.startswith("/v1/messages"):
        return "anthropic"
    if path.startswith("/v1/responses"):
        return "responses"
    if path.startswith("/v1beta/"):
        return "gemini"
    return "openai"


def gemini_route(path: str):
    m = re.search(r"/v1beta/models/([^:/]+)(?::(\w+))?", path)
    if not m:
        return "", ""
    return m.group(1), (m.group(2) or "generateContent")


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for p in content:
            if isinstance(p, str):
                out.append(p)
            elif isinstance(p, dict):
                if p.get("type") in ("text", "input_text", "output_text"):
                    out.append(p.get("text") or "")
        return "\n".join(x for x in out if x)
    return "" if content is None else str(content)


def parse(fmt: str, d: dict, path: str = "") -> dict:
    """返回统一请求：{messages, tools, tool_choice, model, stream}."""
    if fmt == "anthropic":
        msgs = []
        sys = d.get("system")
        if sys:
            t = sys if isinstance(sys, str) else _text_of(sys)
            if t:
                msgs.append({"role": "system", "content": t})
        for m in d.get("messages") or []:
            role = "assistant" if (m.get("role") == "assistant") else "user"
            content = m.get("content")
            if isinstance(content, str):
                msgs.append({"role": role, "content": content})
                continue
            texts, tool_calls, tool_results = [], [], []
            for p in content or []:
                if not isinstance(p, dict):
                    continue
                t = p.get("type")
                if t == "text":
                    texts.append(p.get("text") or "")
                elif t == "tool_use":
                    tool_calls.append({"id": p.get("id", ""), "type": "function",
                                       "function": {
                                           "name": p.get("name", ""),
                                           "arguments": json.dumps(
                                               p.get("input") or {},
                                               ensure_ascii=False)}})
                elif t == "tool_result":
                    c = p.get("content")
                    if isinstance(c, list):
                        c = _text_of(c)
                    tool_results.append({"role": "tool",
                                         "tool_call_id": p.get("tool_use_id", ""),
                                         "content": c if isinstance(c, str)
                                         else json.dumps(c, ensure_ascii=False)})
            if texts or tool_calls:
                msg = {"role": role, "content": "\n".join(texts)}
                if tool_calls:
                    msg["tool_calls"] = tool_calls
                msgs.append(msg)
            msgs.extend(tool_results)
        tools = []
        for t in d.get("tools") or []:
            if not isinstance(t, dict):
                continue
            tools.append({"type": "function", "function": {
                "name": t.get("name", ""),
                "description": t.get("description", ""),
                "parameters": t.get("input_schema") or {}}})
        tc = d.get("tool_choice")
        if isinstance(tc, dict):
            kind = tc.get("type")
            if kind == "any":
                tc = "required"
            elif kind == "auto":
                tc = "auto"
            elif kind == "tool":
                tc = {"type": "function",
                      "function": {"name": tc.get("name", "")}}
            elif kind == "none":
                tc = "none"
        return {"messages": msgs, "tools": tools, "tool_choice": tc,
                "model": d.get("model") or "",
                "stream": bool(d.get("stream"))}

    if fmt == "responses":
        msgs = []
        if d.get("instructions"):
            msgs.append({"role": "system", "content": d["instructions"]})
        inp = d.get("input")
        if isinstance(inp, str):
            msgs.append({"role": "user", "content": inp})
        elif isinstance(inp, list):
            for it in inp:
                if isinstance(it, str):
                    msgs.append({"role": "user", "content": it})
                elif isinstance(it, dict):
                    role = it.get("role") or "user"
                    if role not in ("user", "assistant", "system"):
                        role = "user"
                    text = _text_of(it.get("content")) or (it.get("text") or "")
                    if text:
                        msgs.append({"role": role, "content": text})
        tools = []
        for t in d.get("tools") or []:
            if not isinstance(t, dict):
                continue
            if t.get("type") == "function" or t.get("name"):
                tools.append({"type": "function", "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "parameters": t.get("parameters") or {}}})
        return {"messages": msgs, "tools": tools,
                "tool_choice": d.get("tool_choice"),
                "model": d.get("model") or "",
                "stream": bool(d.get("stream"))}

    if fmt == "gemini":
        _, action = gemini_route(path)
        msgs = []
        si = d.get("systemInstruction") or d.get("system_instruction")
        if si:
            t = _text_of((si or {}).get("parts"))
            if t:
                msgs.append({"role": "system", "content": t})
        for c in d.get("contents") or []:
            role = "assistant" if (c.get("role") or "user") in (
                "model", "assistant") else "user"
            text = ""
            for p in c.get("parts") or []:
                if isinstance(p, dict) and p.get("text"):
                    text += p["text"]
            if text:
                msgs.append({"role": role, "content": text})
        tools = []
        for t in d.get("tools") or []:
            if not isinstance(t, dict):
                continue
            for fd in t.get("functionDeclarations") or []:
                tools.append({"type": "function", "function": {
                    "name": fd.get("name", ""),
                    "description": fd.get("description", ""),
                    "parameters": fd.get("parameters") or {}}})
        return {"messages": msgs, "tools": tools, "tool_choice": None,
                "model": gemini_route(path)[0] or d.get("model") or "",
                "stream": action.startswith("stream")}

    # openai
    msgs = []
    for m in d.get("messages") or []:
        role = m.get("role") or "user"
        out = {"role": role, "content": _text_of(m.get("content"))}
        if m.get("tool_calls"):
            out["tool_calls"] = m["tool_calls"]
        if m.get("tool_call_id"):
            out["tool_call_id"] = m["tool_call_id"]
        msgs.append(out)
    return {"messages": msgs, "tools": d.get("tools") or [],
            "tool_choice": d.get("tool_choice"),
            "model": d.get("model") or "",
            "stream": bool(d.get("stream"))}


# ---------------------------------------------------------------------------
# 响应构造
# ---------------------------------------------------------------------------
def build_full(fmt: str, model: str, text: str, tool_calls: list,
               usage: dict | None = None) -> dict:
    usage = usage or {}
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or 0)

    if fmt == "anthropic":
        content = []
        if text:
            content.append({"type": "text", "text": text})
        for tc in tool_calls or []:
            fn = tc.get("function") or {}
            try:
                inp = json.loads(fn.get("arguments") or "{}")
            except Exception:
                inp = {}
            content.append({"type": "tool_use", "id": tc.get("id", ""),
                            "name": fn.get("name", ""), "input": inp})
        return {"id": "msg_" + uuid.uuid4().hex[:20], "type": "message",
                "role": "assistant", "model": model, "content": content,
                "stop_reason": "tool_use" if tool_calls else "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": pt, "output_tokens": ct}}

    if fmt == "responses":
        out = []
        if text:
            out.append({"type": "message", "id": "msg_" + uuid.uuid4().hex[:20],
                        "status": "completed", "role": "assistant",
                        "content": [{"type": "output_text", "text": text,
                                     "annotations": []}]})
        for tc in tool_calls or []:
            fn = tc.get("function") or {}
            out.append({"type": "function_call", "id": "fc_" + uuid.uuid4().hex[:20],
                        "call_id": tc.get("id", ""), "name": fn.get("name", ""),
                        "arguments": fn.get("arguments") or "{}",
                        "status": "completed"})
        return {"id": "resp_" + uuid.uuid4().hex[:20], "object": "response",
                "created_at": int(time.time()), "model": model,
                "status": "completed", "output": out,
                "usage": {"input_tokens": pt, "output_tokens": ct,
                          "total_tokens": pt + ct}}

    if fmt == "gemini":
        parts = []
        if text:
            parts.append({"text": text})
        for tc in tool_calls or []:
            fn = tc.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except Exception:
                args = {}
            parts.append({"functionCall": {"name": fn.get("name", ""),
                                           "args": args}})
        return {"candidates": [{"content": {"parts": parts, "role": "model"},
                                "finishReason": "STOP", "index": 0,
                                "safetyRatings": []}],
                "usageMetadata": {"promptTokenCount": pt,
                                  "candidatesTokenCount": ct,
                                  "totalTokenCount": pt + ct},
                "modelVersion": model}

    # openai
    msg = {"role": "assistant", "content": text or None}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {"id": "chatcmpl-" + uuid.uuid4().hex[:20],
            "object": "chat.completion", "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "message": msg,
                         "finish_reason": "tool_calls" if tool_calls else "stop"}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct,
                      "total_tokens": pt + ct}}


class StreamWriter:
    """把上游文本/工具事件写成目标协议的 SSE。"""

    def __init__(self, fmt: str, model: str, write):
        self.fmt = fmt
        self.model = model
        self.write = write
        self.cid = ("chatcmpl-" if fmt == "openai" else
                    "msg_" if fmt == "anthropic" else
                    "resp_" if fmt == "responses" else "") + uuid.uuid4().hex[:20]
        self.started = False
        self.text_len = 0

    def start(self):
        if self.started:
            return
        self.started = True
        if self.fmt == "openai":
            self.write("data: " + json.dumps({
                "id": self.cid, "object": "chat.completion.chunk",
                "created": int(time.time()), "model": self.model,
                "choices": [{"index": 0,
                             "delta": {"role": "assistant", "content": ""},
                             "finish_reason": None}]}) + "\n\n")
        elif self.fmt == "anthropic":
            self.write("data: " + json.dumps({
                "type": "message_start", "message": {
                    "id": self.cid, "type": "message", "role": "assistant",
                    "model": self.model, "content": [],
                    "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0}}}) + "\n\n")
            self.write("data: " + json.dumps({
                "type": "content_block_start", "index": 0,
                "content_block": {"type": "text", "text": ""}}) + "\n\n")
        elif self.fmt == "responses":
            self.write("data: " + json.dumps({
                "type": "response.created",
                "response": {"id": self.cid, "model": self.model}}) + "\n\n")
        # gemini: 无需 start 事件

    def delta(self, text: str):
        if not text:
            return
        self.start()
        self.text_len += len(text)
        if self.fmt == "openai":
            self.write("data: " + json.dumps({
                "id": self.cid, "object": "chat.completion.chunk",
                "created": int(time.time()), "model": self.model,
                "choices": [{"index": 0, "delta": {"content": text},
                             "finish_reason": None}]}) + "\n\n")
        elif self.fmt == "anthropic":
            self.write("data: " + json.dumps({
                "type": "content_block_delta", "index": 0,
                "delta": {"type": "text_delta", "text": text}}) + "\n\n")
        elif self.fmt == "responses":
            self.write("data: " + json.dumps({
                "type": "response.output_text.delta", "delta": text}) + "\n\n")
        else:  # gemini
            self.write("data: " + json.dumps({
                "candidates": [{"content": {"parts": [{"text": text}],
                                            "role": "model"}, "index": 0}]}) + "\n\n")

    def finish(self, tool_calls: list | None = None, usage: dict | None = None):
        tc = tool_calls or []
        usage = usage or {}
        self.start()
        if self.fmt == "openai":
            for i, c in enumerate(tc):
                self.write("data: " + json.dumps({
                    "id": self.cid, "object": "chat.completion.chunk",
                    "created": int(time.time()), "model": self.model,
                    "choices": [{"index": 0, "delta": {"tool_calls": [{
                        "index": i, "id": c.get("id", ""), "type": "function",
                        "function": c.get("function")}]},
                        "finish_reason": None}]}) + "\n\n")
            self.write("data: " + json.dumps({
                "id": self.cid, "object": "chat.completion.chunk",
                "created": int(time.time()), "model": self.model,
                "choices": [{"index": 0, "delta": {},
                             "finish_reason": "tool_calls" if tc else "stop"}],
                "usage": usage or None}) + "\n\n")
            self.write("data: [DONE]\n\n")
        elif self.fmt == "anthropic":
            self.write("data: " + json.dumps({
                "type": "content_block_stop", "index": 0}) + "\n\n")
            idx = 1
            for c in tc:
                fn = c.get("function") or {}
                try:
                    inp = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    inp = {}
                self.write("data: " + json.dumps({
                    "type": "content_block_start", "index": idx,
                    "content_block": {"type": "tool_use",
                                      "id": c.get("id", ""),
                                      "name": fn.get("name", ""),
                                      "input": {}}}) + "\n\n")
                self.write("data: " + json.dumps({
                    "type": "content_block_delta", "index": idx,
                    "delta": {"type": "input_json_delta",
                              "partial_json": json.dumps(inp,
                                                         ensure_ascii=False)}}) + "\n\n")
                self.write("data: " + json.dumps({
                    "type": "content_block_stop", "index": idx}) + "\n\n")
                idx += 1
            self.write("data: " + json.dumps({
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use" if tc else "end_turn",
                          "stop_sequence": None},
                "usage": {"output_tokens": max(1, self.text_len // 2)}}) + "\n\n")
            self.write("data: " + json.dumps(
                {"type": "message_stop"}) + "\n\n")
        elif self.fmt == "responses":
            for c in tc:
                fn = c.get("function") or {}
                self.write("data: " + json.dumps({
                    "type": "response.function_call_arguments.delta",
                    "item_id": c.get("id", ""),
                    "delta": fn.get("arguments") or "{}"}) + "\n\n")
            self.write("data: " + json.dumps({
                "type": "response.completed",
                "response": {"id": self.cid, "model": self.model}}) + "\n\n")
        else:  # gemini
            self.write("data: " + json.dumps({
                "candidates": [{"content": {"parts": [], "role": "model"},
                                "finishReason": "STOP", "index": 0}],
                "usageMetadata": usage or {}}) + "\n\n")
            self.write("data: [DONE]\n\n")


def gemini_models(models: list[dict]) -> dict:
    out = []
    for m in models:
        out.append({"name": "models/" + m.get("id", ""),
                    "displayName": m.get("id", ""),
                    "description": m.get("owned_by", ""),
                    "supportedGenerationMethods": [
                        "generateContent", "streamGenerateContent"]})
    return {"models": out}
