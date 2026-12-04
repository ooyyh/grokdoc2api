#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""端到端冒烟：四种协议 + 工具调用 + 流式。

用法：
    python examples/quick_test.py                    # 默认 127.0.0.1:8090
    python examples/quick_test.py http://host:2222   # 指定地址
"""
import json
import sys

from curl_cffi import requests as cffi_requests

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8090").rstrip("/")
s = cffi_requests.Session(impersonate="chrome124")
s.headers.update({"Content-Type": "application/json"})

TOOLS = [{"type": "function", "function": {
    "name": "get_weather",
    "description": "查询城市实时天气",
    "parameters": {"type": "object",
                   "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}]


def show(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name:24s} {detail}")


def chat():
    r = s.post(BASE + "/v1/chat/completions", json={
        "model": "grok-docs",
        "messages": [{"role": "user", "content": "用一句话介绍你自己"}]}, timeout=180)
    d = r.json()
    txt = (d.get("choices") or [{}])[0].get("message", {}).get("content", "")
    show("chat.completions", r.status_code == 200 and bool(txt), txt[:60])
    return txt


def stream():
    r = s.post(BASE + "/v1/chat/completions", json={
        "model": "grok-docs", "stream": True,
        "messages": [{"role": "user", "content": "数到三"}]}, timeout=180,
        stream=True)
    n, buf = 0, []
    for line in r.iter_lines():
        if not line:
            continue
        line = line.decode("utf-8", "replace")
        if not line.startswith("data:"):
            continue
        p = line[5:].strip()
        if p == "[DONE]":
            break
        ev = json.loads(p)
        n += 1
        for ch in ev.get("choices") or []:
            c = (ch.get("delta") or {}).get("content")
            if c:
                buf.append(c)
    r.close()
    show("chat stream", r.status_code == 200 and n > 0, f"{n} events {''.join(buf)[:40]}")


def messages():
    r = s.post(BASE + "/v1/messages", json={
        "model": "grok-docs", "max_tokens": 256,
        "messages": [{"role": "user", "content": "你好"}]}, timeout=180)
    d = r.json()
    txt = (d.get("content") or [{}])[0].get("text", "")
    show("anthropic messages", r.status_code == 200 and bool(txt), txt[:50])


def responses():
    r = s.post(BASE + "/v1/responses", json={
        "model": "grok-docs", "input": "你好"}, timeout=180)
    d = r.json()
    txt = "".join(c.get("text", "") for o in (d.get("output") or [])
                  for c in (o.get("content") or []))
    show("openai responses", r.status_code == 200 and bool(txt), txt[:50])


def gemini():
    r = s.post(BASE + "/v1beta/models/grok-docs:generateContent", json={
        "contents": [{"role": "user", "parts": [{"text": "你好"}]}]}, timeout=180)
    d = r.json()
    try:
        txt = d["candidates"][0]["content"]["parts"][0]["text"]
    except Exception:
        txt = json.dumps(d, ensure_ascii=False)[:60]
    show("gemini generateContent", r.status_code == 200 and bool(txt), txt[:50])


def tool():
    r = s.post(BASE + "/v1/chat/completions", json={
        "model": "grok-docs",
        "messages": [{"role": "user", "content": "北京今天天气怎么样？必须用工具查"}],
        "tools": TOOLS, "tool_choice": "required"}, timeout=180)
    d = r.json()
    calls = (d.get("choices") or [{}])[0].get("message", {}).get("tool_calls") or []
    detail = json.dumps(calls, ensure_ascii=False)[:80] if calls else "no tool_calls"
    show("tool calling", r.status_code == 200 and bool(calls), detail)


if __name__ == "__main__":
    print("target:", BASE)
    for fn in (chat, stream, messages, responses, gemini, tool):
        try:
            fn()
        except Exception as e:
            show(fn.__name__, False, f"{type(e).__name__}: {e}")
