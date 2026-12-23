"""Copy a run's trajectory sources and pull out the lines that carry trajectory parts.

Standalone on purpose: no import from the miner (no adapters, no extractor), only
the standard library, so what it finds is a second opinion on the parser, not a
copy of it. It knows each source format just well enough to tell which lines
hold a tool call, a tool result, a thought (reasoning or text) or a final
answer; it does not pair results with calls or group anything into steps.

For one run dir (<output>/<owner>/<repo>/workflows/<run name>/<run id>) it writes

  <sources>/<path>            each source file, at its path relative to the run dir
                              (agent-artifact members as artifacts/<artifact>/<member>,
                              whether read from the extracted dir or the zip)
  <intermediate>/<path>.jsonl one record per detected line:
                              {"line": n, "parts": [{"kind", "id", "tool", ...}], "data": ...}
                              (a result part of a call that failed has "failed": <why>, see `failure`)

`data` is the line itself, parsed: the JSON event, or for a process log the one
request/reply item (requests repeat the whole conversation, so each item is
kept the first time it appears, at the line its block starts), or for the MCP
gateway log the raw text. `line` counts from 1 in that file.

Sources looked for: the agent job log (logs/<n>_agent.txt, or
logs/run_<id>_agent_logs.txt in trees not migrated yet: Claude, OpenAI and Gemini event streams) and, in the agent artifact, agent-session.jsonl,
copilot-session-state/*/events.jsonl, sandbox/agent/logs/process-*.log,
mcp-logs/rpc-messages.jsonl and mcp-logs/mcp-gateway.log.

  python source_parts.py RUN_DIR OUT_DIR    # writes OUT_DIR/sources and OUT_DIR/intermediate
"""
import json
import re
import sys
import zipfile
from pathlib import Path

TS_PREFIX = re.compile(r"^\S+Z\s+")                       # Actions log timestamp
LOG_PREFIX = re.compile(r"^(\S+Z) \[\w+\] (?:\[[^\]]*\] )?(.*)$")  # Copilot CLI process log
GATEWAY_CALL = re.compile(r"\[client\] MCP tool call request, .*?\btool=(\S+?), args=")
GATEWAY_GUARD = re.compile(r"\[DIFC\] Guard calling backend (\S+) tool (\S+) for metadata")
FINAL_TOOL = "task_complete"  # Copilot CLI's "I'm done" call
# Openers of a multi-line process-log block: (line suffix, opening char, closing line).
# CLI 1.0.52 logs a request as its bare Responses-API `input` array; later CLIs log
# the request object. Replies are a `{` on its own line.
WIRE_OPENERS = (("Wire request: {", "{", "}"), ("Making responses request with input: [", "[", "]"))
# A `******` secret mask that eats the backslash of an escaped quote (`\\"******"`).
MASKED_QUOTE = re.compile(r'(?<!\\)\*{3,}"')

# Agent-artifact members that hold a trajectory record.
SESSION_LOG = "agent-session.jsonl"
SESSION_STATE_LOG = re.compile(r"^sandbox/agent/logs/copilot-session-state/[^/]+/events\.jsonl$")
PROCESS_LOG = re.compile(r"^sandbox/agent/logs/process-[^/]*\.log$")
RPC_LOG = "mcp-logs/rpc-messages.jsonl"
GATEWAY_LOG = "mcp-logs/mcp-gateway.log"
ARTIFACT_MEMBERS = [re.compile(rf"^{re.escape(SESSION_LOG)}$"), SESSION_STATE_LOG, PROCESS_LOG,
                    re.compile(rf"^{re.escape(RPC_LOG)}$"), re.compile(rf"^{re.escape(GATEWAY_LOG)}$")]


JOB_LOG = re.compile(r"^logs/\d+_agent\.txt$")


def pick_job_log(paths, run_id) -> str | None:
    """The agent job log among run-dir-relative paths: logs/<n>_agent.txt, whose number varies
    by run, else the name it had before misc/rename_logs.py."""
    paths = set(paths)
    old = f"logs/run_{run_id}_agent_logs.txt"
    return next(iter(sorted(p for p in paths if JOB_LOG.match(p))), old if old in paths else None)


def find_job_log(run_dir: Path) -> str | None:
    logs = Path(run_dir) / "logs"
    if not logs.is_dir():
        return None
    return pick_job_log((f"logs/{p.name}" for p in logs.iterdir()), Path(run_dir).name)


def sniff(event: dict) -> str | None:
    """Which job-log event stream a JSON event belongs to, by its shape alone."""
    if "parts" in event or "candidates" in event:
        return "google"
    if event.get("type") in ("system", "assistant", "user", "result") and "role" not in event:
        return "claude"
    if (event.get("role") in ("system", "user", "assistant", "tool", "developer")
            or event.get("type") in ("function_call", "function_call_output", "reasoning")):
        return "openai"
    return None


# ------------------------------------------------------------------ finding the sources

def agent_artifacts(run_dir: Path) -> list[Path]:
    """The run's agent artifact, as extracted dirs and zips: `agent`, or `agent-artifacts`
    as older gh-aw named it (sorted after `agent`, so its members only fill gaps)."""
    run_dir = Path(run_dir)
    artifact = re.compile(rf"^artifact_{re.escape(run_dir.name)}_agent(-artifacts)?_\d+$")
    artifacts = run_dir / "artifacts"
    if not artifacts.is_dir():
        return []
    found = []
    for entry in artifacts.iterdir():
        m = artifact.match(entry.name[:-4] if entry.name.endswith(".zip") else entry.name)
        if m and (entry.is_dir() or entry.suffix == ".zip"):
            found.append((bool(m.group(1)), entry.suffix == ".zip", entry.name, entry))
    return [entry for *_, entry in sorted(found)]


def find_sources(run_dir: Path) -> dict[str, bytes]:
    """Relative path -> bytes of every source file the run has."""
    run_dir = Path(run_dir)
    found = {}
    log = find_job_log(run_dir)
    if log is not None:
        found[log] = (run_dir / log).read_bytes()
    for entry in agent_artifacts(run_dir):
        stem = entry.name[:-4] if entry.name.endswith(".zip") else entry.name
        if entry.is_dir():
            for path in sorted(p for p in entry.rglob("*") if p.is_file()):
                member = path.relative_to(entry).as_posix()
                if any(m.match(member) for m in ARTIFACT_MEMBERS):
                    found.setdefault(f"artifacts/{stem}/{member}", path.read_bytes())
        elif entry.suffix == ".zip":
            try:
                with zipfile.ZipFile(entry) as zf:
                    for member in zf.namelist():
                        if any(m.match(member) for m in ARTIFACT_MEMBERS):
                            found.setdefault(f"artifacts/{stem}/{member}", zf.read(member))
            except zipfile.BadZipFile:
                continue
    return found


# ------------------------------------------------------------------ did a call fail

# A shell's exit status as the tools report it: Copilot's bash ends its output with the
# marker, Claude's Bash starts with it (and flags the result), Codex puts it in metadata.
_EXIT_CODE = re.compile(r"<(?:exited with|shellId: \S+ completed with) exit code (\d+)>\s*\Z|\AExit code (\d+)\b")
# Results that are the tool runner's own refusal or error, not the tool's output: only
# matched at the very start, since outputs (files, issues, logs) mention errors all the time.
_FAILED_START = re.compile(
    r"\A\s*(?:Error\b|error:|Tool '[^']*' does not exist|Permission denied because|Path does not exist|"
    r"Invalid \w+: |MCP error -?\d+|failed to \w+)", re.I)


def as_text(value) -> str:
    """A result's content as text: strings as they are, content blocks joined."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in value)
    if isinstance(value, dict) and isinstance(value.get("content"), (str, list)):
        return as_text(value["content"])
    return "" if value is None else json.dumps(value, ensure_ascii=False)


def failure(content, flagged: bool = False) -> str | None:
    """Why a tool result counts as a failed call, or None. `flagged` is the source's own
    error flag (Claude is_error, Copilot session success: false, MCP error / isError);
    without one (Copilot process logs, OpenAI, Gemini) it is inferred from the text."""
    text = as_text(content)
    first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")[:120]
    if flagged:
        return f"flagged as an error: {first}" if first else "flagged as an error"
    if m := _EXIT_CODE.search(text.rstrip()):
        code = int(m.group(1) or m.group(2))
        return f"exit code {code}" if code else None
    if text.lstrip().startswith("{") and '"exit_code"' in text:
        try:
            meta = json.loads(text).get("metadata") or {}
        except (ValueError, AttributeError):
            meta = {}
        if isinstance(meta.get("exit_code"), int) and meta["exit_code"]:
            return f"exit code {meta['exit_code']}"
    if _FAILED_START.match(text):
        return f"error message: {first}"
    return None


# ------------------------------------------------------------------ what a line holds

def _blocks(value):
    return [b for b in value if isinstance(b, dict)] if isinstance(value, list) else []


def _part(kind, id_=None, tool=None, **extra):
    return {"kind": kind, "id": id_, "tool": tool, **extra}


def _result(id_, content, flagged=False, tool=None, **extra):
    """A result part, with `failed` (the reason) when the call failed."""
    reason = failure(content, flagged)
    return _part("result", id_, tool, **extra, **({"failed": reason} if reason else {}))


def event_parts(event: dict) -> list[dict]:
    """The trajectory parts in one event or item, whatever its format:
    Claude stream-json, OpenAI chat / responses items, Gemini parts, Copilot session events."""
    parts = []
    kind, role = event.get("type"), event.get("role")
    message = event.get("message") if isinstance(event.get("message"), dict) else {}
    data = event.get("data") if isinstance(event.get("data"), dict) else {}

    # Claude: content blocks under "message", in the job log's stream-json events
    # (type assistant/user) and in agent-session.jsonl's own (tool.execution_start,
    # assistant.reasoning, ...). Text in a user message is the prompt, not a thought.
    blocks = _blocks(message.get("content")) if "role" not in event else []
    if blocks:
        by_assistant = message.get("role") == "assistant" or str(kind).startswith("assistant")
        for b in blocks:
            t = b.get("type")
            if t == "tool_use":
                parts.append(_part("call", b.get("id"), b.get("name")))
            elif t in ("thinking", "text") and by_assistant:
                parts.append(_part("thought"))
            elif t == "tool_result":
                parts.append(_result(b.get("tool_use_id"), b.get("content"), bool(b.get("is_error"))))
    elif kind == "result" and "role" not in event:
        parts.append(_part("final"))

    # Copilot session events.
    elif kind == "assistant.message":
        if data.get("reasoningText") or data.get("content"):
            parts.append(_part("thought"))
        for req in data.get("toolRequests") or []:
            if req.get("name") == FINAL_TOOL:
                parts.append(_part("final", req.get("toolCallId"), FINAL_TOOL))
            else:
                parts.append(_part("call", req.get("toolCallId"), req.get("name")))
    elif kind == "tool.execution_complete":
        error = data.get("error")
        content = (data.get("result") or {}).get("content") if isinstance(data.get("result"), dict) else None
        if content is None and error is not None:
            content = error.get("message", error) if isinstance(error, dict) else error
        parts.append(_result(data.get("toolCallId"), content, data.get("success") is False))
    elif kind == "session.result" and not data.get("parentToolCallId"):
        parts.append(_part("final"))

    # OpenAI responses items (job log and Copilot process logs).
    elif kind in ("function_call", "custom_tool_call"):
        parts.append(_part("call", event.get("call_id") or event.get("id"), event.get("name")))
    elif kind in ("function_call_output", "custom_tool_call_output"):
        parts.append(_result(event.get("call_id"), event.get("output")))
    elif kind == "reasoning":
        if any(isinstance(s, dict) and s.get("text") for s in event.get("summary") or []):
            parts.append(_part("thought"))

    # OpenAI chat messages (job log, Copilot process-log requests and replies).
    elif role == "assistant":
        content = event.get("content")
        if (event.get("reasoning_text") or event.get("reasoning_content")
                or (isinstance(content, str) and content.strip())
                or any(b.get("text") for b in _blocks(content))):
            parts.append(_part("thought"))
        for c in event.get("tool_calls") or []:
            if not isinstance(c, dict):
                continue
            fn = c.get("function") or c.get("custom") or {}
            name = fn.get("name")
            parts.append(_part("final" if name == FINAL_TOOL else "call", c.get("id"), name))
    elif role == "tool":
        parts.append(_result(event.get("tool_call_id"), event.get("content")))

    # Gemini.
    for b in _blocks(event.get("parts")) + [b for cand in _blocks(event.get("candidates"))
                                            for b in _blocks((cand.get("content") or {}).get("parts"))]:
        if "functionCall" in b:
            parts.append(_part("call", None, (b["functionCall"] or {}).get("name")))
        elif "functionResponse" in b:
            response = (b["functionResponse"] or {}).get("response")
            flagged = isinstance(response, dict) and "error" in response and "output" not in response
            parts.append(_result(None, response, flagged, (b["functionResponse"] or {}).get("name")))
        elif b.get("text"):
            parts.append(_part("thought"))
    return parts


# ------------------------------------------------------------------ per format

def json_lines(text: str, strip_ts: bool):
    for number, raw in enumerate(text.splitlines(), 1):
        line = (TS_PREFIX.sub("", raw, count=1) if strip_ts else raw).strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            yield number, event


def scan_events(text: str, strip_ts: bool) -> list[dict]:
    """Job logs and session logs: one JSON event per line."""
    return [{"line": n, "parts": p, "data": e} for n, e in json_lines(text, strip_ts) if (p := event_parts(e))]


def scan_rpc(text: str) -> list[dict]:
    """The MCP gateway transcript: tools/call requests and the responses to them.
    The responses carry no usable id; pairing them is left to the reader."""
    out = []
    for number, e in json_lines(text, strip_ts=False):
        tag, kind = e.get("event"), e.get("type")
        payload = e.get("payload") if isinstance(e.get("payload"), dict) else {}
        server = e.get("server_id")
        if tag == "rpc_request" or kind == "REQUEST":
            if (e.get("method") or payload.get("method")) == "tools/call":
                out.append({"line": number, "parts": [_part("call", None, (payload.get("params") or {}).get("name"),
                                                            server=server)], "data": e})
        elif tag == "rpc_response" or kind == "RESPONSE":
            result = payload.get("result")
            if isinstance(result, dict) and "content" not in result and not e.get("error"):
                continue  # not a tools/call answer: tools/list, initialize, ...
            is_error = bool(e.get("error")) or (isinstance(result, dict) and bool(result.get("isError")))
            content = e.get("error") or (result if isinstance(result, dict) else payload)
            out.append({"line": number, "parts": [_result(None, content, is_error, server=server)], "data": e})
    return out


def scan_gateway(text: str) -> list[dict]:
    """mcp-gateway.log: one line per MCP call the agent made (and, in older logs,
    per metadata lookup the gateway's guard made, which is not the agent's)."""
    out = []
    for number, raw in enumerate(text.splitlines(), 1):
        if m := GATEWAY_CALL.search(raw):
            out.append({"line": number, "parts": [_part("call", None, m.group(1))], "data": raw})
        elif m := GATEWAY_GUARD.search(raw):
            out.append({"line": number, "parts": [_part("guard-call", None, m.group(2), server=m.group(1))],
                        "data": raw})
    return out


def load_masked_json(text: str):
    """(json.loads(text), masks repaired), or (None, 0). On a parse error the
    `MASKED_QUOTE` closest before it gets its backslash back, while each repair
    moves the error forward; only a text that then parses is accepted."""
    repaired, floor = 0, -1
    while True:
        try:
            return json.loads(text), repaired
        except json.JSONDecodeError as error:
            found = [m.end() - 1 for m in MASKED_QUOTE.finditer(text, 0, error.pos + 1) if m.end() - 1 > floor]
            if not found or repaired >= 1000:
                return None, 0
            text = text[:found[-1]] + "\\" + text[found[-1]:]
            floor, repaired = found[-1] + 1, repaired + 1
        except ValueError:
            return None, 0


def wire_blocks(text: str):
    """(timestamp, start line, body) of each pretty-printed request/reply in a process log.
    A request logged as a bare input array comes back as {"input": [...]}."""
    lines = text.split("\n")
    stamp, i = "", 0
    while i < len(lines):
        m = LOG_PREFIX.match(lines[i].rstrip("\r"))
        body = m.group(2) if m else lines[i].rstrip("\r")
        stamp = m.group(1) if m else stamp
        opener = ("{", "}") if body == "{" else next(
            ((o, c) for suffix, o, c in WIRE_OPENERS if body.endswith(suffix)), None)
        if opener:
            j = i + 1
            while j < len(lines) and lines[j].rstrip("\r") != opener[1]:
                j += 1
            obj, _ = load_masked_json(opener[0] + "\n".join(lines[i + 1:j + 1]))
            if isinstance(obj, list):
                obj = {"input": obj}
            if isinstance(obj, dict):
                yield stamp, i + 1, obj
            i = j
        i += 1


def _texts(item: dict) -> tuple:
    values = [item.get("reasoning_text"), item.get("reasoning_content")]
    content = item.get("content")
    values += [content] if isinstance(content, str) else [b.get("text") for b in _blocks(content)]
    values += [s.get("text") for s in _blocks(item.get("summary"))]
    return tuple(v.strip() for v in values if isinstance(v, str) and v.strip())


def scan_process_logs(texts: dict[str, str]) -> dict[str, list[dict]]:
    """Copilot CLI process logs, in time order (they rotate): the items of every
    request and reply, each part kept the first time it appears in any of them.
    A reply's call comes back in the next request in another shape, so calls and
    results are told apart by id and thoughts by their text, not by the item."""
    seen, out = set(), {path: [] for path in texts}

    def first_stamp(text):
        m = re.search(r"^(\S+Z) ", text, re.M)
        return m.group(1) if m else ""

    for path in sorted(texts, key=lambda p: first_stamp(texts[p])):
        for _, number, body in wire_blocks(texts[path]):
            items = body.get("messages") or body.get("input")
            if not isinstance(items, list):
                items = [(c or {}).get("message") for c in body.get("choices") or []]
            for item in items:
                if not isinstance(item, dict):
                    continue
                new = []
                for part in event_parts(item):
                    if part["kind"] == "thought":
                        keys = {("thought", t) for t in _texts(item)}
                    else:
                        keys = {(part["kind"], part["id"] or json.dumps(item, sort_keys=True, ensure_ascii=False))}
                    if keys - seen:
                        new.append(part)
                    seen |= keys
                if new:
                    out[path].append({"line": number, "parts": new, "data": item})
    return out


def scan(sources: dict[str, bytes]) -> dict[str, list[dict]]:
    """Relative path -> detected records, for every source."""
    texts = {p: b.decode("utf-8", errors="replace") for p, b in sources.items()}
    found = scan_process_logs({p: t for p, t in texts.items() if re.search(r"/process-[^/]*\.log$", p)})
    for path, text in texts.items():
        if path in found:
            continue
        if path.startswith("logs/"):
            found[path] = scan_events(text, strip_ts=True)
        elif path.endswith("rpc-messages.jsonl"):
            found[path] = scan_rpc(text)
        elif path.endswith("mcp-gateway.log"):
            found[path] = scan_gateway(text)
        else:
            found[path] = scan_events(text, strip_ts=False)
    return found


# ------------------------------------------------------------------ writing

def collect(run_dir: Path, sources_dir: Path, intermediate_dir: Path) -> dict[str, dict[str, int]]:
    """Copy the run's sources into sources_dir and write their detected lines into
    intermediate_dir. Returns relative path -> part kind -> count."""
    sources = find_sources(Path(run_dir))
    counts = {}
    for path, records in scan(sources).items():
        target = Path(sources_dir) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(sources[path])
        parts = Path(intermediate_dir) / f"{path}.jsonl"
        parts.parent.mkdir(parents=True, exist_ok=True)
        with open(parts, "w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        tally = counts.setdefault(path, {})
        for record in records:
            for part in record["parts"]:
                kinds = [part["kind"]] + (["failed"] if part.get("failed") else [])
                for kind in kinds:
                    tally[kind] = tally.get(kind, 0) + 1
    return counts


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[-1].strip(), file=sys.stderr)
        return 2
    run_dir, out = Path(argv[0]), Path(argv[1])
    if not run_dir.is_dir():
        print(f"No run dir at {run_dir}.", file=sys.stderr)
        return 1
    counts = collect(run_dir, out / "sources", out / "intermediate")
    if not counts:
        print("No sources found.", file=sys.stderr)
        return 1
    for path, tally in counts.items():
        print(f"{path}: " + (", ".join(f"{n} {k}" for k, n in sorted(tally.items())) or "nothing detected"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
