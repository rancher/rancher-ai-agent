#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["websockets>=13"]
# ///
"""liz-mcp: a stdio MCP server that lets MCP clients (agent CLIs, IDEs) talk to Liz.

It connects to the same WebSocket that the Rancher UI uses, through the Rancher API proxy,
with a Rancher API token (non-interactive login). Liz then acts with that user's Rancher
permissions, and its human-validation and plan-approval steps still apply.

Environment:
  RANCHER_URL         https://rancher.example.com
  RANCHER_TOKEN       Rancher API token of a user with the "Liz (Rancher AI Assistant) User" global role
  INSECURE_SKIP_TLS   "true" to skip TLS verification (lab use only)
  LIZ_MCP_TIMEOUT     seconds to wait for one Liz turn before returning the partial answer (default 300)
  LIZ_MCP_PROGRESS_FILE  optional file path; progress lines are appended to it (for clients that do not
                      show MCP progress notifications: watch it with tail -f)
  LIZ_MCP_RAW         optional file path; every raw WebSocket frame is appended to it

Tools:
  list_liz_agents                          Liz agents available to this user
  ask_liz(prompt, chat_id?, agent?)        send a request; returns the chat_id and Liz's answer
  confirm_liz(chat_id, approve, feedback?) answer a pending confirmation or plan approval
"""
import json
import os
import re
import ssl
import inspect
import sys
import time

PROXY_PATH = "/api/v1/namespaces/cattle-ai-agent-system/services/http:rancher-ai-agent:80/proxy/v1/ws/messages"
SERVER_INFO = {"name": "liz-mcp", "version": "0.3.0"}
PROTOCOL_VERSIONS = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"]
# The planner closes and reopens <message> between subtasks; wait this long after a
# </message> for more output before treating the turn as finished.
END_GRACE_SECONDS = 3
# Longest wait for one Liz turn. Liz streams while it works, so this is a total deadline,
# not an idle timeout; after it, the partial answer is returned. Override with LIZ_MCP_TIMEOUT.
TURN_TIMEOUT_SECONDS = 300
PROGRESS_EVERY_SECONDS = 15

ERROR_TAGS = ("error", "chat-error", "auth-error")


class LizError(Exception):
    """Errors reported to the MCP client as tool errors."""


def ws_url(rancher_url: str, chat_id: str | None = None) -> str:
    base = rancher_url.rstrip("/")
    base = re.sub(r"^https://", "wss://", base)
    base = re.sub(r"^http://", "ws://", base)
    return base + PROXY_PATH + (f"/{chat_id}" if chat_id else "")


def _raw(frame: str) -> None:
    path = os.environ.get("LIZ_MCP_RAW")
    if path:
        with open(path, "a") as f:
            f.write(frame + "\n")


def connect(chat_id: str | None = None):
    """Open a WebSocket to Liz. Returns (connection, chat-metadata dict)."""
    from websockets.exceptions import ConnectionClosed, InvalidStatus
    from websockets.sync.client import connect as ws_connect

    url, token = os.environ.get("RANCHER_URL"), os.environ.get("RANCHER_TOKEN")
    if not url or not token:
        raise LizError("RANCHER_URL and RANCHER_TOKEN must be set")
    ssl_ctx = None
    if url.startswith("https://"):
        ssl_ctx = ssl.create_default_context()
        if os.environ.get("INSECURE_SKIP_TLS", "").lower() == "true":
            ssl_ctx.check_hostname = False
            ssl_ctx.verify_mode = ssl.CERT_NONE
    try:
        kwargs = {"additional_headers": {"Cookie": f"R_SESS={token}"}, "ssl": ssl_ctx,
                  "open_timeout": 30, "max_size": None}
        if "legacy" in inspect.signature(ws_connect).parameters:
            kwargs["legacy"] = True  # websockets >= 17: plain connection object, closed by the caller
        conn = ws_connect(ws_url(url, chat_id), **kwargs)
        first = conn.recv(timeout=60)
    except InvalidStatus as e:
        code = e.response.status_code
        hint = {401: "the Rancher token is invalid or expired",
                403: "the user may lack the liz-user global role",
                404: "Liz (rancher-ai-agent) is not installed in this Rancher"}.get(code, "")
        raise LizError(f"Rancher refused the connection: HTTP {code}" + (f" ({hint})" if hint else ""))
    except ConnectionClosed as e:
        raise LizError(f"Liz closed the connection (code {e.rcvd.code if e.rcvd else '?'}): "
                       "the token was rejected or the chat_id belongs to another user")
    _raw(first)
    errors = _tag_bodies(first, ERROR_TAGS)
    if errors:
        conn.close()
        raise LizError("Liz error: " + " | ".join(_error_text(e) for e in errors))
    m = re.search(r"<chat-metadata>(.*?)</chat-metadata>", first, re.S)
    return conn, (json.loads(m.group(1)) if m else {})


def _tag_bodies(text: str, tags) -> list[str]:
    names = "|".join(re.escape(t) for t in tags)
    return [m.group(2) for m in re.finditer(rf"<({names})>(.*?)</\1>", text, re.S)]


def _error_text(body: str) -> str:
    try:
        return json.loads(body).get("message", body).strip()
    except (ValueError, AttributeError):
        return body.strip()


def _turn_timeout() -> float:
    try:
        return float(os.environ.get("LIZ_MCP_TIMEOUT", TURN_TIMEOUT_SECONDS))
    except ValueError:
        return TURN_TIMEOUT_SECONDS


def _progress_events(frame: str) -> list[str]:
    """Short, human-readable progress lines for the interesting parts of a frame."""
    events = []
    for body in _tag_bodies(frame, ["processing-subagent-start"]):
        try:
            events.append(f"Liz: asking its {json.loads(body).get('name', '?')} agent")
        except ValueError:
            pass
    for body in _tag_bodies(frame, ["mcp-response"]):
        try:
            items = json.loads(body)
            items = items if isinstance(items, list) else [items]
            names = [f"{i.get('kind', '?')} {i.get('name', '')}".strip() for i in items if isinstance(i, dict)][:3]
            events.append("Liz: read " + (", ".join(names) if names else "tool results") +
                          (f" (+{len(items) - 3} more)" if len(items) > 3 else ""))
        except ValueError:
            events.append("Liz: read tool results")
    if "<confirmation-response>" in frame:
        events.append("Liz: waiting for confirmation")
    return events


def read_turn(conn, notify=None) -> tuple[str, bool]:
    """Read frames until Liz has finished the turn or the deadline passes.

    Returns (stream, finished). ``notify(message)`` is called with progress updates.
    """
    from websockets.exceptions import ConnectionClosed

    notify = notify or (lambda _msg: None)
    start = time.monotonic()
    deadline = start + _turn_timeout()
    last_note = last_frame = start
    buf, grace = "", False
    while True:
        now = time.monotonic()
        if now >= deadline:
            return buf, False
        wait = min(END_GRACE_SECONDS if grace else deadline - now, max(0.1, last_note + PROGRESS_EVERY_SECONDS - now))
        try:
            frame = conn.recv(timeout=wait)
        except TimeoutError:
            now = time.monotonic()
            if grace and now - last_frame >= END_GRACE_SECONDS:
                return buf, True
            if now - last_note >= PROGRESS_EVERY_SECONDS:
                notify(f"Liz: still working ({int(now - start)} s)")
                last_note = now
            continue
        except ConnectionClosed:
            return buf, True
        last_frame = time.monotonic()
        _raw(frame)
        buf += frame
        for event in _progress_events(frame):
            notify(event)
            last_note = time.monotonic()
        tail = buf.rstrip()
        if tail.endswith("</message>"):
            grace = True  # the planner may open another message
        elif re.search(r"</(?:chat-error|auth-error)>$", tail):
            return buf, True
        else:
            grace = False


def summarize_confirmation(body: str) -> str:
    """Short version of a <confirmation-response> (human validation of a tool call)."""
    try:
        items = json.loads(body)
    except ValueError:
        return body[:500]
    lines = []
    for it in items if isinstance(items, list) else [items]:
        if not isinstance(it, dict):
            continue
        r = it.get("resource") or {}
        ns = f"{r['namespace']}/" if r.get("namespace") else ""
        lines.append(f"- {it.get('type', 'change')}: {r.get('kind', '?')} {ns}{r.get('name', '?')}"
                     f" on cluster {r.get('cluster', '?')}")
        p = it.get("payload")
        if isinstance(p, dict) and isinstance(p.get("patch"), list):
            for op in p["patch"]:
                lines.append(f"    {op.get('op')} {op.get('path')} = {json.dumps(op.get('value'))[:120]}")
        elif isinstance(p, dict) and it.get("type") == "create":
            spec = p.get("spec") or {}
            images = [c.get("image") for c in (spec.get("template", {}).get("spec", {}).get("containers") or [])]
            extra = {k: spec[k] for k in ("replicas",) if k in spec}
            if extra or images:
                lines.append(f"    {json.dumps(extra)} images={images}")
    return "\n".join(lines)


def summarize_plan(body: str) -> str:
    """Short version of a <plan> event (planner subtasks)."""
    try:
        plan = json.loads(body)
    except ValueError:
        return body[:500]
    lines = []
    for i, t in enumerate(plan.get("tasks") or [], 1):
        line = f"{i}. [{t.get('agent', '?')}] {t.get('task', '')}"
        if t.get("additionalInfo"):
            line += f" ({t['additionalInfo']})"
        if t.get("status") and t["status"] != "pending":
            line += f" - {t['status']}"
        lines.append(line)
    return "\n".join(lines)


def parse_turn(buf: str) -> dict:
    """Turn Liz's tagged stream into plain text plus the pending step, if any."""
    errors = [_error_text(e) for e in _tag_bodies(buf, ERROR_TAGS)]
    confirmations = _tag_bodies(buf, ["confirmation-response"])
    plans = [json.loads(p) for p in _tag_bodies(buf, ["plan"]) if p.strip().startswith("{")]
    agents = list(dict.fromkeys(re.findall(r'<processing-subagent-start>\s*\{\s*"name"\s*:\s*"([^"]+)"', buf)))

    text = re.sub(r"<(confirmation-response|plan|mcp-response|processing-subagent-start|processing-subagent-end"
                  r"|error|chat-error|auth-error|agent-metadata|chat-metadata|stop-message)>.*?</\1>", "", buf, flags=re.S)
    text = re.sub(r"</?[a-z][a-z0-9-]*(?: [^>]*)?>", "", text).strip()

    pending = None
    last_plan = plans[-1] if plans else None
    if confirmations:
        pending = {"kind": "confirmation", "summary": summarize_confirmation(confirmations[-1])}
    elif last_plan and last_plan.get("approval") and last_plan.get("status") == "pending":
        pending = {"kind": "plan", "summary": summarize_plan(json.dumps(last_plan))}
    elif last_plan and last_plan.get("awaitingInput"):
        pending = {"kind": "question", "summary": summarize_plan(json.dumps(last_plan))}
    return {"text": text, "agents": agents, "errors": errors, "pending": pending,
            "plan": summarize_plan(json.dumps(last_plan)) if last_plan and not pending else None}


def format_result(chat_id: str, turn: dict, finished: bool = True) -> str:
    out = f"chat_id: {chat_id}\n\n"
    if turn["agents"]:
        out += f"(answered by Liz agent: {', '.join(turn['agents'])})\n\n"
    out += turn["text"] or "(no text)"
    if turn["plan"]:
        out += "\n\nPlan:\n" + turn["plan"]
    if turn["errors"]:
        out += "\n\nLiz error: " + " | ".join(turn["errors"])
    p = turn["pending"]
    if p and p["kind"] == "confirmation":
        out += ("\n\nLiz is waiting for confirmation of this change:\n" + p["summary"] +
                "\nShow the user this change. After the user decides, call confirm_liz with this chat_id.")
    elif p and p["kind"] == "plan":
        out += ("\n\nLiz is waiting for approval of this plan:\n" + p["summary"] +
                "\nShow the user this plan. After the user decides, call confirm_liz with this chat_id "
                "(approve=true, approve=false, or feedback to change the plan).")
    if not finished:
        out += (f"\n\nLiz did not finish within {int(_turn_timeout())} s, so the text above is partial. "
                "Tell the user. To try again, ask a narrower question (name the cluster and namespace), "
                "or set LIZ_MCP_TIMEOUT for a longer wait.")
    if p and p["kind"] == "question":
        out += ("\n\nLiz's plan is paused on a question to the user (see above):\n" + p["summary"] +
                "\nAsk the user, then send the answer with ask_liz and this chat_id.")
    return out


def talk(prompt: str, chat_id: str | None = None, agent: str = "", connect_fn=connect, notify=None) -> tuple[str, bool]:
    conn, meta = connect_fn(chat_id)
    try:
        chat_id = meta.get("chatId", chat_id)
        req = {"prompt": prompt}
        if agent:
            req["agent"] = agent
        conn.send(json.dumps(req))
        stream, finished = read_turn(conn, notify)
        turn = parse_turn(stream)
    finally:
        conn.close()
    return format_result(chat_id, turn, finished), bool(turn["errors"]) or not finished


def tool_list_agents(args, connect_fn=connect, notify=None):
    conn, meta = connect_fn(None)
    conn.close()
    rows = []
    for a in meta.get("agents", []):
        desc = a.get("displayName") or a.get("description") or ""
        rows.append(f"- {a.get('name')}" + (f": {desc}" if desc and desc != "needs_oauth2" else "") +
                    f" ({a.get('status', 'unknown')})" +
                    (" - needs an OAuth2 login, which liz-mcp cannot do" if a.get("description") == "needs_oauth2" else ""))
    return "\n".join(rows) or "No Liz agents are available to this user.", False


def tool_ask(args, connect_fn=connect, notify=None):
    if not args.get("prompt"):
        raise LizError("prompt is required")
    return talk(args["prompt"], args.get("chat_id") or None, args.get("agent") or "", connect_fn, notify)


def tool_confirm(args, connect_fn=connect, notify=None):
    if not args.get("chat_id"):
        raise LizError("chat_id is required")
    feedback = (args.get("feedback") or "").strip()
    answer = feedback if feedback else ("yes" if args.get("approve") else "no")
    return talk(answer, args["chat_id"], "", connect_fn, notify)


TOOLS = {
    "list_liz_agents": (tool_list_agents,
                        "List the Liz agents (Rancher, Fleet, provisioning, ...) this user can use.",
                        {"type": "object", "properties": {}}),
    "ask_liz": (tool_ask,
                "Ask Rancher's AI assistant (Liz) a question or give it a task. Liz uses its own agents and acts "
                "with the Rancher permissions of the configured token. Returns a chat_id; pass it back to continue "
                "the same conversation (also to answer a question Liz asked).",
                {"type": "object", "required": ["prompt"], "properties": {
                    "prompt": {"type": "string", "description": "The request for Liz, in plain language."},
                    "chat_id": {"type": "string", "description": "Continue this Liz chat (optional)."},
                    "agent": {"type": "string", "description": "Send the request to one Liz agent by name (optional)."}}}),
    "confirm_liz": (tool_confirm,
                    "Answer a pending Liz confirmation or plan approval. Only call this after the user has approved, "
                    "rejected or commented on the change or plan Liz proposed.",
                    {"type": "object", "required": ["chat_id", "approve"], "properties": {
                        "chat_id": {"type": "string"},
                        "approve": {"type": "boolean", "description": "true applies the change or plan, false cancels it."},
                        "feedback": {"type": "string",
                                     "description": "Plans only: the user's requested changes; Liz makes a new plan."}}}),
}


def _write(msg: dict) -> None:
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def handle(req: dict, connect_fn=connect, emit=_write) -> dict | None:
    """Handle one JSON-RPC message. Returns the response, or None for notifications."""
    method, rid, params = req.get("method"), req.get("id"), req.get("params") or {}
    if rid is None:
        return None
    resp = {"jsonrpc": "2.0", "id": rid}
    if method == "initialize":
        v = params.get("protocolVersion")
        resp["result"] = {"protocolVersion": v if v in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                          "capabilities": {"tools": {}}, "serverInfo": SERVER_INFO}
    elif method == "tools/list":
        resp["result"] = {"tools": [{"name": n, "description": d, "inputSchema": s} for n, (_, d, s) in TOOLS.items()]}
    elif method == "tools/call":
        name = params.get("name")
        if name not in TOOLS:
            resp["error"] = {"code": -32602, "message": f"unknown tool {name}"}
            return resp
        token = (params.get("_meta") or {}).get("progressToken")
        count = [0]

        def notify(message):
            path = os.environ.get("LIZ_MCP_PROGRESS_FILE")
            if path:
                with open(path, "a") as f:
                    f.write(f"{time.strftime('%H:%M:%S')} {message}\n")
            # MCP progress notifications; only sent when the client asked for them
            if token is None:
                return
            count[0] += 1
            emit({"jsonrpc": "2.0", "method": "notifications/progress",
                  "params": {"progressToken": token, "progress": count[0], "message": message}})

        try:
            text, is_error = TOOLS[name][0](params.get("arguments") or {}, connect_fn, notify)
        except LizError as e:
            text, is_error = str(e), True
        except Exception as e:  # report, do not crash the server
            text, is_error = f"liz-mcp error: {type(e).__name__}: {e}", True
        resp["result"] = {"content": [{"type": "text", "text": text}], "isError": is_error}
    elif method == "ping":
        resp["result"] = {}
    else:
        resp["error"] = {"code": -32601, "message": f"method {method} not supported"}
    return resp


def main() -> None:
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
        except ValueError:
            _write({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
            continue
        resp = handle(req)
        if resp is not None:
            _write(resp)


if __name__ == "__main__":
    main()
