"""Check a random sample of extracted trajectories against their sources.

A trajectory is only as good as its parser, so this script re-reads the source
of each sampled run with its own small reader -- not the adapters -- and checks
that `trajectory.json` / `trajectory_iterations.json` say the same thing:

  completeness  every tool call in the source is an action, and nothing else is
  fidelity      tool names, arguments and results equal the source, in order
  pairing       each result sits with the call it answers (exact ids for Claude,
                OpenAI, and Copilot's session and full-request logs; for results
                taken from Copilot's MCP transcript, which has no usable ids,
                each pairing is graded exact / error-named / argument-match /
                ambiguous)
  thoughts      every thinking/text block reached some step's `thought`
  dropped-input event lines that failed to parse (truncation), and whether the
                provider latched for the file is the one most lines sniff as
  flattening    trajectory.json is exactly the flattening of the iterations
  output        `output` matches the gh audit / safe-outputs items it came from,
                and each created item has a safe-output call behind it
  turns         Claude only: the `result` events' bookkeeping vs the stream
  copilot-source Copilot only: which of its records the trajectory was built
                from (a warning if it predates the choice)
  cross-source  the other records in the agent artifact as second opinions:
                Claude's agent-session.jsonl; for Copilot, the agent's own MCP
                calls in the gateway transcript, and the full-request log when
                the session log was used
  determinism   re-running the miner's parser (scripts/parser/) reproduces the stored files
  failed-calls  info, not a finding: which tool calls failed, by the source's own
                error flag or, where it has none, by the marker in the output
                (exit code, a runner error at its start; see source_parts.failure)

A Copilot trajectory is checked against the record it says it came from (its
iterations' system step names it), each read here by its own reader.

The sample is drawn from runs whose agent job log was downloaded; runs without
one (expired, never ran, not retrieved) are left out. A run with a log but no
trajectory is checked too, for what it lacks instead:

  no-trajectory the job log's event stream and every Copilot record in the
                agent artifact hold no tool call or text the extractor missed
  determinism   the parser still extracts nothing from it

It also writes a review report that puts every step next to the source lines it
came from, so the sample can be checked by eye and the verdicts recorded:

  <report dir>/report.html   per run: the checks, then every step with sources
  <report dir>/checks.csv    one row per run per check
  <report dir>/review.csv    one row per run, with empty verdict/notes columns
  <report dir>/sample.json   seed and runs, to reproduce the sample
  <report dir>/sources/<owner>/<repo>/<run id>/       copies of the run's source files
  <report dir>/intermediate/<owner>/<repo>/<run id>/  per source file, the lines in it that
                             carry trajectory parts (calls, results, thoughts, finals)

The last two are written by source_parts.py, which imports nothing from the
miner, so they are an independent reading of the sources (see its docstring).
The copy is made before a run is checked, and the checks read the sources from
it, finding and sniffing them with source_parts, never with the miner's helpers.

Replication package version: standalone, it needs only the standard library,
source_parts.py (beside it) and, for `determinism` alone, scripts/parser/: the
six miner modules the parser is made of (trajectory_extractor and what it
imports), copied unchanged. Everything is fixed:

  input   data/referencia/<owner>/<repo>/actions_runs.json, every run the miner
          selected, and data/referencia/<owner>/<repo>/workflows/<run name>/<run id>/,
          the folder of each run drawn, as the miner wrote it (logs, artifacts,
          summary, trajectory)
  output  data/replica/ (the report files listed above)
  sample  seed 1821733448, 10 runs

data/referencia holds only the folders of the 10 runs that seed drew from the
miner's full output tree. Its actions_runs.json files still list all 15,623
selected runs, so the pool, and so the draw and its order, are the original's:
the drawn runs keep their full entries, the others are placeholders (id,
run_attempt, name, "placeholder": true) with no folder, which the draw skips
like any run with nothing retrieved.

Reads only data/referencia; no token, no network.

  python scripts/validate_trajectories.py
"""
import csv
import html
import json
import logging
import random
import re
import shutil
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import source_parts
from source_parts import GATEWAY_LOG, PROCESS_LOG, RPC_LOG, SESSION_LOG, SESSION_STATE_LOG, TS_PREFIX

PACKAGE_DIR = Path(__file__).resolve().parent.parent
REFERENCE_DIR = PACKAGE_DIR / "data" / "referencia"   # the runs, as the miner wrote them
REPLICA_DIR = PACKAGE_DIR / "data" / "replica"        # where the report goes
SEED = 1821733448
SAMPLE = 10

# The parser, for `determinism` alone. Its modules import each other by bare
# name, so their folder goes on the path. Sources are found and read by
# source_parts.py and the readers here, never by the parser's adapters or helpers.
sys.path.insert(0, str(Path(__file__).resolve().parent / "parser"))
import paths  # noqa: E402
from trajectory_extractor import TrajectoryExtractor  # noqa: E402

RUNS_FILENAME = "actions_runs.json"
UNSAFE_PATH_CHARS = '<>:"/\\|?*'


def safe_path_name(name):
    """A run's display name as the single path component the miner stored it under
    (the miner's actions_extractor.safe_path_name, copied so nothing is imported)."""
    cleaned = "".join("_" if c in UNSAFE_PATH_CHARS or ord(c) < 32 else c for c in name)
    # Windows silently drops trailing dots and spaces.
    cleaned = cleaned.rstrip(". ")
    return cleaned or "_"


def _shown(path: Path) -> str:
    """A path as the report shows it: relative to the package, so the report doesn't depend on where it sits."""
    try:
        return Path(path).resolve().relative_to(PACKAGE_DIR).as_posix()
    except ValueError:
        return str(path)


# The Copilot record names the extractor writes into a trajectory's system step.
SOURCE_SESSION, SOURCE_WIRE, SOURCE_WIRE_RPC, SOURCE_RPC = "agent-session", "wire-requests", "wire-responses+rpc", "rpc"

PASS, WARN, FAIL, SKIP, INFO = "pass", "warn", "fail", "skip", "info"
# Copilot records whose calls and results carry the model's own call ids.
COPILOT_ID_SOURCES = (SOURCE_SESSION, SOURCE_WIRE)
LINE_ENGINES = ("claude", "openai", "google")  # engines read from the job log
COPILOT_RECORDS = (SOURCE_SESSION, SOURCE_WIRE, SOURCE_WIRE_RPC, SOURCE_RPC)  # the extractor's order
# The engine gh-aw set the agent job up for (`export GH_AW_ENGINE="copilot"`), for a run with
# no trajectory to say which; gh-aw ids that differ from the trajectory's (log format) names are mapped.
_ENGINE_VAR = re.compile(r'\bGH_AW_(?:INFO_)?ENGINE(?:_ID)?[=:]\s*"?([A-Za-z][\w-]*)')
GH_AW_ENGINES = {"codex": "openai", "gemini": "google"}

# Copilot pairing grades, best first. Only the first three can be checked.
EXACT, ERROR_NAMED, ARGUMENT_MATCH, AMBIGUOUS = "exact", "error-named", "argument-match", "ambiguous"
CHECKABLE_GRADES = (EXACT, ERROR_NAMED, ARGUMENT_MATCH)

# Safe outputs whose tool is named after the target workflow, not the item type,
# and whose item doesn't record which workflow: no name to match a call by.
WORKFLOW_ITEM_TYPES = {"call_workflow", "dispatch_workflow"}

PREVIEW_CHARS = 600
FULL_CHARS = 20000


# --------------------------------------------------------------------------- helpers

def _load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def canon(value: Any) -> str:
    """One string per value, so equal JSON compares equal however it was spelled."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _snip(value: Any, limit: int = 80) -> str:
    text = value if isinstance(value, str) else canon(value)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "..."


def _lines(numbers) -> str:
    numbers = sorted(n for n in numbers if n)
    if not numbers:
        return ""
    shown = ", ".join(str(n) for n in numbers[:8])
    return shown + (f" (+{len(numbers) - 8})" if len(numbers) > 8 else "")


# Call ids are meant to be unique per run, but they aren't always: a subagent running on a model that
# numbers its calls per conversation (Kimi's `Read:2`) repeats ids another subagent already used. So
# calls, replies and actions are keyed by (id, n), the nth time that id occurs, which is the plain id
# key (id, 0) whenever ids are unique. The nth call with an id in the trajectory is the nth in the
# source, and likewise for results.

def _nth(ids) -> list[tuple]:
    seen, keys = Counter(), []
    for i in ids:
        keys.append((i, seen[i]))
        seen[i] += 1
    return keys


def _answered(calls: list, replies: list) -> list[tuple]:
    """Per reply, the key of the call it answers: the latest call with its id above it in the source."""
    lines: dict = {}
    for c in calls:
        lines.setdefault(c.id, []).append(c.line)
    return [(p.id, max(0, sum(1 for ln in lines.get(p.id, ()) if ln < p.line) - 1)) for p in replies]


def _matched_replies(src, traj) -> list:
    """Per trajectory result, the source reply it is (None if none): the nth result with an id is
    the nth reply with it."""
    by_key = dict(zip(_nth(p.id for p in src.replies), src.replies))
    return [by_key.get(k) for k in _nth(x.get("call_id") for _, x in traj.results)]


# --------------------------------------------------------------------------- what the source says

@dataclass
class Call:
    id: str | None
    tool: str | None
    args: Any
    line: int
    server: str | None = None


@dataclass
class Reply:
    id: str | None          # the call it answers, when the format says so
    content: Any
    is_error: bool
    line: int
    server: str | None = None
    grade: str | None = None        # Copilot: how surely `expected` is the right call
    expected: str | None = None     # Copilot: the call it must answer, if determinable


@dataclass
class Source:
    path: str
    lines: list[str] = field(default_factory=list)
    calls: list[Call] = field(default_factory=list)
    replies: list[Reply] = field(default_factory=list)
    thoughts: list[tuple[str, int]] = field(default_factory=list)
    finals: list[tuple[dict, int]] = field(default_factory=list)
    assistant_ids: set = field(default_factory=set)
    malformed_events: list[int] = field(default_factory=list)  # look like events, don't parse
    mask_repaired: list[int] = field(default_factory=list)  # process-log blocks read after a mask repair
    skipped_requests: list[int] = field(default_factory=list)  # logged requests a replies-only read left out
    malformed_other: int = 0
    multiline_blocks: int = 0      # a bare "{": pretty-printed JSON spread over lines
    ignored_types: Counter = field(default_factory=Counter)
    sniffed: Counter = field(default_factory=Counter)
    unattributed: int = 0          # Copilot: response with nothing in flight
    non_call_answers: list[int] = field(default_factory=list)  # Copilot: attributed, but not a tools/call answer
    guard_calls: int = 0           # Copilot rpc: calls the gateway's guard made, not the agent
    rpc: "Source | None" = None    # Copilot wire-responses+rpc: the gateway transcript the results came from


_sniff = source_parts.sniff


def _blocks(content) -> list[dict]:
    return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []


def _json_lines(src: Source, text: str, strip_ts: bool):
    """Yield (line number, event) for every JSON object line, tallying the rest."""
    src.lines = text.splitlines()
    for number, raw in enumerate(src.lines, 1):
        line = (TS_PREFIX.sub("", raw, count=1) if strip_ts else raw).strip()
        if not line.startswith("{"):
            continue
        if line == "{":
            src.multiline_blocks += 1
            continue
        try:
            event = json.loads(line)
        except ValueError:
            if '"type"' in line[:40] or '"role"' in line[:40] or '"event"' in line[:40]:
                src.malformed_events.append(number)
            else:
                src.malformed_other += 1
            continue
        if isinstance(event, dict):
            src.sniffed[_sniff(event)] += 1
            yield number, event


def read_claude(path: str, text: str) -> Source:
    src = Source(path)
    for number, event in _json_lines(src, text, strip_ts=True):
        kind = event.get("type")
        message = event.get("message") if isinstance(event.get("message"), dict) else {}
        if kind == "assistant":
            if message.get("id") and message.get("content"):
                src.assistant_ids.add(message["id"])
            for block in _blocks(message.get("content")):
                if block.get("type") == "tool_use":
                    src.calls.append(Call(block.get("id"), block.get("name"), block.get("input"), number))
                elif block.get("type") == "thinking":
                    src.thoughts.append((block.get("thinking") or "", number))
                elif block.get("type") == "text":
                    src.thoughts.append((block.get("text") or "", number))
        elif kind == "user":
            for block in _blocks(message.get("content")):
                if block.get("type") == "tool_result":
                    src.replies.append(Reply(block.get("tool_use_id"), block.get("content"),
                                             bool(block.get("is_error")), number))
        elif kind == "result":
            src.finals.append((event, number))
        elif kind != "system":
            src.ignored_types[str(kind)] += 1
    return src


def read_openai(path: str, text: str) -> Source:
    src = Source(path)
    for number, event in _json_lines(src, text, strip_ts=True):
        kind, role = event.get("type"), event.get("role")
        if kind == "function_call":
            src.calls.append(Call(event.get("call_id") or event.get("id"), event.get("name"),
                                  _maybe_json(event.get("arguments")), number))
        elif kind == "function_call_output":
            src.replies.append(Reply(event.get("call_id"), event.get("output"), False, number))
        elif kind == "reasoning":
            text_ = " ".join(s.get("text", "") for s in event.get("summary") or [] if isinstance(s, dict))
            src.thoughts.append((text_, number))
        elif role == "assistant":
            content = event.get("content")
            if isinstance(content, str):
                src.thoughts.append((content, number))
            for part in _blocks(content):
                if part.get("type") in {"text", "output_text"}:
                    src.thoughts.append((part.get("text") or "", number))
            for call in event.get("tool_calls") or []:
                fn = call.get("function") or {}
                src.calls.append(Call(call.get("id"), fn.get("name"), _maybe_json(fn.get("arguments")), number))
        elif role == "tool":
            src.replies.append(Reply(event.get("tool_call_id"), event.get("content"), False, number))
        elif role not in {"system", "developer", "user"}:
            src.ignored_types[str(kind or role)] += 1
    return src


def read_google(path: str, text: str) -> Source:
    src = Source(path)
    for number, event in _json_lines(src, text, strip_ts=True):
        parts = event.get("parts") or []
        for cand in event.get("candidates") or []:
            parts = parts + ((cand.get("content") or {}).get("parts") or [])
        for part in _blocks(parts):
            if "functionCall" in part:
                fc = part["functionCall"]
                src.calls.append(Call(None, fc.get("name"), fc.get("args"), number))
            elif "functionResponse" in part:
                src.replies.append(Reply(None, part["functionResponse"].get("response"), False, number))
            elif "text" in part:
                src.thoughts.append((part.get("text") or "", number))
    return src


_QUOTED = re.compile(r'"([^"]+)"')


def _arg_tokens(value: Any):
    if isinstance(value, dict):
        for nested in value.values():
            yield from _arg_tokens(nested)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            yield from _arg_tokens(nested)
    elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
        if len(str(value)) >= 4:
            yield str(value)


def read_copilot(path: str, text: str, gateway: dict | None = None) -> Source:
    """Calls numbered copilot-1.. in request order, as the adapter numbers them,
    and each response graded by how surely its call can be told from the stream.

    With `gateway` (see `gateway_agent_calls`), the guard's own calls are not
    numbered and neither they nor the responses they are graded to count; they
    stay in flight while they are, since they take responses too. Without it,
    every call counts, as the parser did before it knew about the guard."""
    src = Source(path)
    pending: dict[str, list[Call]] = {}
    seq = guard_seq = 0
    if gateway is not None:
        gateway = {"agent": list(gateway["agent"]) if gateway.get("agent") is not None else None,
                   "guards": list(gateway.get("guards") or [])}
    for number, event in _json_lines(src, text, strip_ts=False):
        tag, kind = event.get("event"), event.get("type")
        server = event.get("server_id") or "unknown"
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        if tag == "rpc_request" or kind == "REQUEST":
            if (event.get("method") or payload.get("method")) != "tools/call":
                continue
            params = payload.get("params") or {}
            if gateway is not None and _is_guard(gateway, server, params.get("name"), params.get("arguments")):
                guard_seq += 1
                call = Call(f"guard-{guard_seq}", params.get("name"), params.get("arguments"), number, server)
                src.guard_calls += 1
            else:
                seq += 1
                call = Call(f"copilot-{seq}", params.get("name"), params.get("arguments"), number, server)
                src.calls.append(call)
            pending.setdefault(server, []).append(call)
        elif tag == "rpc_response" or kind == "RESPONSE":
            result = payload.get("result")
            if isinstance(result, dict) and "tools" in result:
                continue
            queue = pending.get(server) or []
            error = event.get("error")
            if error:
                content, is_error = error, True
            elif isinstance(result, dict):
                blocks = result.get("content")
                if isinstance(blocks, list):
                    content = "\n".join(b.get("text", "") if isinstance(b, dict) and b.get("type") == "text"
                                        else json.dumps(b, ensure_ascii=False) for b in blocks)
                else:
                    content = blocks
                is_error = bool(result.get("isError"))
            else:
                content, is_error = payload.get("_raw", payload), True
            if not queue:
                src.unattributed += 1
                continue
            if isinstance(result, dict) and "content" not in result and not error:
                src.non_call_answers.append(number)
            reply = Reply(None, content, is_error, number, server)
            reply.grade, chosen = _grade(queue, error, content)
            reply.expected = chosen.id if reply.grade in CHECKABLE_GRADES else None
            queue.remove(chosen)
            if chosen.id.startswith("guard-"):
                continue
            src.replies.append(reply)
        elif kind:
            src.ignored_types[str(kind)] += 1
    return src


def _grade(queue: list[Call], error, content) -> tuple[str, Call]:
    """How determinable the answered call is, and which one to retire from the queue."""
    if len(queue) == 1:
        return EXACT, queue[0]
    if error:
        quoted = set(_QUOTED.findall(error)) if isinstance(error, str) else set()
        named = [c for c in queue if c.tool in quoted]
        if len({c.tool for c in named}) == 1 and len(named) == 1:
            return ERROR_NAMED, named[0]
        return AMBIGUOUS, (named or queue)[0]
    if isinstance(content, str):
        scores = [sum(1 for t in _arg_tokens(c.args) if t in content) for c in queue]
        best = max(scores)
        if best > 0 and scores.count(best) == 1:
            return ARGUMENT_MATCH, queue[scores.index(best)]
        if best > 0:
            return AMBIGUOUS, queue[scores.index(best)]
    return AMBIGUOUS, queue[0]


# ----- Copilot. Which record a Copilot trajectory came from is in its
# iterations' system step; each has its own reader here, and the trajectory is
# checked against the one it claims (see copilot_adapter for the four).

COPILOT_FINAL_TOOL = "task_complete"   # the CLI's "I'm done" call; its summary is the final text
_AGENT_CALL = re.compile(r"\[client\] MCP tool call request, .*?\btool=(\S+?), args=(.*)$")
_DIFC_GUARD = re.compile(r"\[DIFC\] Guard calling backend (\S+) tool (\S+) for metadata")
_GATEWAY_RPC = re.compile(r"\[rpc\] (\S+?)→tools/call \d+b (\{.*)$")
_LOG_PREFIX = re.compile(r"^(\S+Z) \[\w+\] (?:\[[^\]]*\] )?(.*)$")


def _text_blocks(value: Any) -> Any:
    """MCP / responses content blocks as the text the model saw."""
    if not isinstance(value, list):
        return value
    return "\n".join(b.get("text", "") if isinstance(b, dict) and b.get("type") in ("text", "input_text", "output_text")
                     else json.dumps(b, ensure_ascii=False) for b in value)


def _redacted_equal(a: Any, b: Any) -> bool:
    """Equal JSON, with the gateway's `[REDACTED]` matching anything, as a
    whole value or inside a string."""
    if a == "[REDACTED]" or b == "[REDACTED]":
        return True
    if isinstance(a, str) and isinstance(b, str) and ("[REDACTED]" in a or "[REDACTED]" in b):
        masked, plain = (a, b) if "[REDACTED]" in a else (b, a)
        return re.fullmatch(".*?".join(map(re.escape, masked.split("[REDACTED]"))), plain, re.S) is not None
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_redacted_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_redacted_equal(x, y) for x, y in zip(a, b))
    return a == b


def gateway_agent_calls(text: str | None) -> dict:
    """From mcp-gateway.log: the agent's own MCP calls (`agent`, None if the
    log never says), else the guard's announced lookups (`guards`)."""
    agent, guards, announced = [], [], []
    for line in (text or "").splitlines():
        m = _AGENT_CALL.search(line)
        if m:
            agent.append((m.group(1), _maybe_json(m.group(2))))
            continue
        m = _DIFC_GUARD.search(line)
        if m:
            announced.append((m.group(1), m.group(2)))
            continue
        m = _GATEWAY_RPC.search(line) if announced else None
        if m:
            payload = _maybe_json(m.group(2))
            params = (payload.get("params") or {}) if isinstance(payload, dict) else {}
            if (m.group(1), params.get("name")) in announced:
                announced.remove((m.group(1), params.get("name")))
                guards.append((m.group(1), params.get("name"), params.get("arguments")))
    return {"agent": agent or None, "guards": guards}


def _is_guard(gateway: dict, server: str, tool: str, args: Any) -> bool:
    agent = gateway.get("agent")
    if agent is not None:
        hit = next((c for c in agent if c[0] == tool and (not isinstance(c[1], dict) or _redacted_equal(args, c[1]))), None)
        if hit is None:
            return True
        agent.remove(hit)
        return False
    hit = next((g for g in gateway.get("guards") or [] if g[:2] == (server, tool) and _redacted_equal(args, g[2])), None)
    if hit is not None:
        gateway["guards"].remove(hit)
    return hit is not None


def read_copilot_session(path: str, text: str) -> Source:
    """agent-session.jsonl (or events.jsonl): ids on both ends of every call."""
    src = Source(path)
    summaries, final_calls = set(), set()
    for number, event in _json_lines(src, text, strip_ts=False):
        kind, data = event.get("type"), event.get("data")
        if not isinstance(data, dict):
            continue
        if kind == "assistant.message":
            if isinstance(data.get("reasoningText"), str):
                src.thoughts.append((data["reasoningText"], number))
            if isinstance(data.get("content"), str) and data["content"] not in summaries:
                src.thoughts.append((data["content"], number))
            for req in data.get("toolRequests") or []:
                if req.get("name") == COPILOT_FINAL_TOOL:
                    args = req.get("arguments")
                    summary = args.get("summary") if isinstance(args, dict) else args
                    summaries.add(summary)
                    final_calls.add(req.get("toolCallId"))
                    src.thoughts.append((summary or "", number))
                else:
                    src.calls.append(Call(req.get("toolCallId"), req.get("name"), req.get("arguments"), number))
        elif kind == "tool.execution_complete" and data.get("toolCallId") not in final_calls:
            result = data.get("result") if isinstance(data.get("result"), dict) else {}
            ok = data.get("success", True) is not False
            content = result.get("content")
            if content is None and not ok:
                content = data.get("error")
                content = content.get("message", content) if isinstance(content, dict) else content
            src.replies.append(Reply(data.get("toolCallId"), content, not ok, number))
        elif kind == "session.result" and not data.get("parentToolCallId"):
            src.finals.append((data, number))
    return src


def _wire_blocks(src: Source, texts: list[str]) -> list[tuple[str, int, dict]]:
    """(timestamp, line, body) of each logged model request / reply, in time order.

    The logs are concatenated into `src.lines`, so a line number points into
    that concatenation (files in time order)."""
    blocks = []
    for text in texts:
        base = len(src.lines)
        lines = text.split("\n")
        src.lines.extend(lines)
        stamp, i = "", 0
        while i < len(lines):
            line = lines[i].rstrip("\r")
            m = _LOG_PREFIX.match(line)
            body = m.group(2) if m else line
            stamp = m.group(1) if m else stamp
            opener = ("{", "}") if body == "{" else next(
                ((o, c) for suffix, o, c in source_parts.WIRE_OPENERS if body.endswith(suffix)), None)
            if opener:
                j = i + 1
                while j < len(lines) and lines[j].rstrip("\r") != opener[1]:
                    j += 1
                # A `******` mask can eat an escaped quote's backslash; repaired here as in the parser.
                obj, repaired = source_parts.load_masked_json(opener[0] + "\n".join(lines[i + 1:j + 1]))
                if isinstance(obj, list):
                    obj = {"input": obj}  # CLI 1.0.52 logs a request as its bare input array
                if repaired:
                    src.mask_repaired.append(base + i + 1)
                if isinstance(obj, dict) and ("messages" in obj or "input" in obj or "choices" in obj):
                    blocks.append((stamp, base + i + 1, obj))
                elif not isinstance(obj, dict):
                    src.malformed_events.append(base + i + 1)
                i = j
            i += 1
    blocks.sort(key=lambda b: b[0])
    return blocks


def _wire_call_id(item: dict) -> str | None:
    cid = item.get("call_id") or item.get("id")
    if (item.get("type") or "").startswith("custom_tool_call") and cid and not cid.startswith("custom_"):
        cid = "custom_" + cid
    return cid


def read_copilot_wire(path: str, texts: list[str], replies_only: bool = False) -> Source:
    """The CLI process log: model requests (whole conversation so far) and replies.

    Every call and output is recorded by id the first time it shows up; with
    `replies_only` (older CLIs log no requests) only the replies are read."""
    src = Source(path)
    seen_calls, seen_out, final_calls, thought_texts = set(), set(), set(), set()

    def thought(text, number):
        if isinstance(text, str) and text.strip() and text.strip() not in thought_texts:
            thought_texts.add(text.strip())
            src.thoughts.append((text, number))

    def call(cid, name, args, number):
        if cid in seen_calls:
            return
        seen_calls.add(cid)
        if name == COPILOT_FINAL_TOOL:
            final_calls.add(cid)
            thought(args.get("summary") if isinstance(args, dict) else args, number)
        else:
            src.calls.append(Call(cid, name, args, number))

    for _, number, body in _wire_blocks(src, texts):
        items = body.get("messages") or body.get("input")
        if isinstance(items, list):
            if replies_only:
                src.skipped_requests.append(number)
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                kind, role = item.get("type"), item.get("role")
                if kind in ("function_call", "custom_tool_call"):
                    args = item.get("input") if kind == "custom_tool_call" else _maybe_json(item.get("arguments"))
                    call(_wire_call_id(item), item.get("name"), args, number)
                elif kind in ("function_call_output", "custom_tool_call_output") or role == "tool":
                    cid = _wire_call_id(item) if kind else item.get("tool_call_id")
                    if cid not in seen_out and cid not in final_calls:
                        seen_out.add(cid)
                        content = item.get("output") if kind else item.get("content")
                        src.replies.append(Reply(cid, _text_blocks(content), False, number))
                elif kind == "reasoning":
                    for part in item.get("summary") or []:
                        if isinstance(part, dict):
                            thought(part.get("text"), number)
                elif role == "assistant":
                    for field_ in ("reasoning_text", "reasoning_content"):
                        thought(item.get(field_), number)
                    content = item.get("content")
                    thought(content if isinstance(content, str) else None, number)
                    for part in _blocks(content):
                        thought(part.get("text"), number)
                    for c in item.get("tool_calls") or []:
                        fn = c.get("function") or {}
                        call(c.get("id"), fn.get("name"), _maybe_json(fn.get("arguments")), number)
            continue
        for choice in body.get("choices") or []:
            message = (choice or {}).get("message") or {}
            for field_ in ("reasoning_text", "reasoning_content"):
                thought(message.get(field_), number)
            content = message.get("content")
            thought(content if isinstance(content, str) else None, number)
            for c in message.get("tool_calls") or []:
                if c.get("type") == "custom":
                    call(c.get("id"), (c.get("custom") or {}).get("name"), (c.get("custom") or {}).get("input"), number)
                else:
                    fn = c.get("function") or {}
                    call(c.get("id"), fn.get("name"), _maybe_json(fn.get("arguments")), number)
    return src


def read_session(text: str) -> tuple[dict, dict]:
    """agent-session.jsonl: Claude Code's own copy of the stream, re-typed."""
    calls, results, seen = [], [], set()
    for line in text.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        message = event.get("message") if isinstance(event.get("message"), dict) else {}
        for block in _blocks(message.get("content")):
            # A block written twice is one call; only a different block under the same id is another.
            if canon(block) in seen:
                continue
            if block.get("type") == "tool_use" and block.get("id"):
                calls.append(block)
            elif block.get("type") == "tool_result" and block.get("tool_use_id"):
                results.append(block)
            else:
                continue
            seen.add(canon(block))
    # Keyed by (id, n), see _nth.
    return (dict(zip(_nth(b["id"] for b in calls), calls)),
            dict(zip(_nth(b["tool_use_id"] for b in results), results)))


# --------------------------------------------------------------------------- what the trajectory says

@dataclass
class Traj:
    data: dict
    iterations: dict
    actions: list[tuple[int, dict]]   # (iteration index, action)
    results: list[tuple[int, dict]]


def load_traj(run_dir: Path) -> Traj | None:
    data = _load_json(run_dir / "trajectory" / "trajectory.json")
    iterations = _load_json(run_dir / "trajectory" / "trajectory_iterations.json")
    if not isinstance(data, dict) or not isinstance(iterations, dict):
        return None
    actions, results = [], []
    for index, it in enumerate(iterations.get("iterations") or []):
        actions += [(index, a) for a in it.get("actions") or []]
        results += [(index, r) for r in it.get("results") or []]
    return Traj(data, iterations, actions, results)


# --------------------------------------------------------------------------- the run under test

@dataclass
class Run:
    owner: str
    repo: str
    run: dict
    run_name: str
    run_dir: Path
    traj: Traj | None = None
    engine: str | None = None
    copilot_source: str | None = None   # which Copilot record the trajectory says it came from
    copilot_results_source: str | None = None   # and its results, when another record gave them
    source: Source | None = None
    no_trajectory: bool = False   # has an agent log but no trajectory.json: checked for what it lacks
    parts: dict | None = None     # source_parts.collect: source path -> part kind -> count
    files: dict[str, bytes] | None = None   # source path -> bytes, as source_parts copied them
    files_from: str = ""          # where `files` was read: the report's sources/ copy, or the run dir
    failures: list[dict] | None = None   # check_failed_calls: {tool, call_id, line, reason, flagged}
    checks: list[tuple[str, str, str]] = field(default_factory=list)
    # report helpers: call id -> source line, and per trajectory result index -> source line
    result_lines: dict[int, int] = field(default_factory=dict)
    result_grades: dict[int, str] = field(default_factory=dict)

    @property
    def run_id(self):
        return self.run.get("id")

    @property
    def label(self):
        return f"{self.owner}/{self.repo} {self.run_id}"

    def parts_path(self, folder: str) -> str:
        """Where this run's copied sources / detected lines go, relative to the report dir."""
        return f"{folder}/{self.owner}/{self.repo}/{self.run_id}"

    @property
    def status(self):
        states = {s for _, s, _ in self.checks}
        return FAIL if FAIL in states else WARN if WARN in states else PASS

    def add(self, check, status, detail=""):
        self.checks.append((check, status, detail))


def candidates(root: Path) -> list[tuple[str, str, dict, Path]]:
    """Every selected run, in a fixed order so a seed always draws the same sample."""
    found = []
    for owner in sorted(p for p in root.iterdir() if p.is_dir()):
        for repo in sorted(p for p in owner.iterdir() if p.is_dir()):
            selection = _load_json(repo / RUNS_FILENAME)
            if not isinstance(selection, dict):
                continue
            for run in selection.get("workflow_runs") or []:
                if run.get("id") is not None:
                    found.append((owner.name, repo.name, run, repo))
    found.sort(key=lambda c: (c[0], c[1], c[2]["id"], c[2].get("run_attempt") or 1))
    return found


def make_run(owner, repo, run, repo_dir: Path) -> Run:
    name = safe_path_name(run.get("name") or "")
    return Run(owner, repo, run, name, repo_dir / "workflows" / name / str(run["id"]))


def agent_log(r: Run) -> str | None:
    """The agent job log's path relative to the run dir, or None."""
    if r.files is not None:
        return source_parts.pick_job_log(r.files, r.run_id)
    return source_parts.find_job_log(r.run_dir)


def load_files(r: Run, copied: Path | None = None):
    """The run's source files, preferably from source_parts' copy under `copied`,
    else found by source_parts in the run dir."""
    if copied is not None and copied.is_dir():
        r.files = {p.relative_to(copied).as_posix(): p.read_bytes() for p in copied.rglob("*") if p.is_file()}
        r.files_from = "copied sources"
    else:
        r.files = source_parts.find_sources(r.run_dir)
        r.files_from = "run dir (source_parts)"


def _files(r: Run) -> dict[str, bytes]:
    if r.files is None:
        load_files(r)
    return r.files


def _decode(data: bytes | None) -> str | None:
    return None if data is None else data.decode("utf-8", errors="replace")


def read_agent_log(r: Run) -> str | None:
    log = agent_log(r)
    if log is None:
        return None
    if r.files is None:  # drawing the sample: read the one file without copying the rest
        try:
            return (r.run_dir / log).read_text(encoding="utf-8")
        except OSError:
            return None
    return _decode(r.files[log])


def agent_members(r: Run) -> dict[str, str]:
    """Agent-artifact member -> its source path, from the first artifact that has it."""
    members = {}
    # `agent` before `agent-artifacts`, the older name, as source_parts.agent_artifacts orders them.
    for path in sorted((p for p in _files(r) if p.startswith("artifacts/")),
                       key=lambda p: ("_agent-artifacts_" in p, p)):
        members.setdefault(path.split("/", 2)[2], path)
    return members


def read_member(r: Run, member: str | None) -> str | None:
    path = agent_members(r).get(member) if member else None
    return _decode(_files(r).get(path)) if path else None


def has_agent_artifact(r: Run) -> bool:
    return bool(source_parts.agent_artifacts(r.run_dir))


def _aw_info_engine(r: Run) -> str | None:
    """`engine_id` from gh-aw's aw_info.json, in the agent artifact (newer ones keep it
    under runtime/), else in whichever other artifact has it (`activation`, `info`)."""
    import zipfile
    artifacts = r.run_dir / "artifacts"
    entries = source_parts.agent_artifacts(r.run_dir)
    if artifacts.is_dir():
        entries += sorted(p for p in artifacts.glob(f"artifact_{r.run_id}_*.zip") if p not in entries)
    texts = []
    for entry in entries:
        if entry.is_dir():
            texts += [p.read_text(encoding="utf-8", errors="replace") for p in sorted(entry.rglob("aw_info.json"))]
            continue
        try:
            with zipfile.ZipFile(entry) as zf:
                texts += [zf.read(n).decode("utf-8", errors="replace") for n in zf.namelist()
                          if n == "aw_info.json" or n.endswith("/aw_info.json")]
        except zipfile.BadZipFile:
            continue
    for text in filter(None, texts):
        try:
            engine = json.loads(text).get("engine_id")
        except (ValueError, AttributeError):
            continue
        if isinstance(engine, str) and engine:
            return engine.lower()
    return None


def guess_engine(r: Run, text: str) -> str | None:
    """The engine of a run with no trajectory to name it: the provider its event
    lines sniff as, else the engine gh-aw set the run up for (aw_info.json, else
    the job log's environment). gh-aw ids are mapped to the trajectory's names."""
    sniffed = Counter()
    for raw in text.splitlines():
        line = TS_PREFIX.sub("", raw, count=1).strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and (name := _sniff(event)):
            sniffed[name] += 1
    if sniffed:
        return sniffed.most_common(1)[0][0]
    m = _ENGINE_VAR.search(text)
    engine = _aw_info_engine(r) or (m.group(1).lower() if m else None)
    return GH_AW_ENGINES.get(engine, engine)


def copilot_results_source_of(traj: Traj) -> str | None:
    """The record a session trajectory's results were taken from, if not the session's."""
    for step in traj.iterations.get("system") or []:
        content = step.get("content") if isinstance(step, dict) else None
        if isinstance(content, dict) and content.get("engine") == "copilot":
            return content.get("results_source")
    return None


def copilot_source_of(traj: Traj) -> str | None:
    """The record a Copilot trajectory was built from, from its system step;
    None for one extracted before the extractor chose between records."""
    for step in traj.iterations.get("system") or []:
        content = step.get("content") if isinstance(step, dict) else None
        if isinstance(content, dict) and content.get("engine") == "copilot":
            return content.get("source")
    return None


def _first_stamp(text: str) -> str:
    m = re.search(r"^(\S+Z) ", text, re.M)
    return m.group(1) if m else ""


def load_copilot_source(r: Run) -> Source | None:
    read = lambda name: read_member(r, name)  # noqa: E731
    members = agent_members(r)
    which = r.copilot_source
    if which == SOURCE_SESSION:
        name = SESSION_LOG if SESSION_LOG in members else next(
            (n for n in members if SESSION_STATE_LOG.match(n)), None)
        text = read(name) if name else None
        if text is None:
            return None
        src = read_copilot_session(f"{name} (agent artifact)", text)
        if r.copilot_results_source == SOURCE_WIRE:
            # The session keeps a display copy of some outputs (failed calls,
            # apply_patch); the model's own copy is in the process log's requests.
            texts = sorted((read(n) or "" for n in members if PROCESS_LOG.match(n)), key=_first_stamp)
            sent = {p.id: p.content for p in read_copilot_wire("process log", texts).replies
                    if p.content is not None}
            for p in src.replies:
                if p.id in sent:
                    p.content = sent[p.id]
        return src
    if which in (SOURCE_WIRE, SOURCE_WIRE_RPC):
        texts = sorted((read(n) or "" for n in members if PROCESS_LOG.match(n)), key=_first_stamp)
        if not texts:
            return None
        src = read_copilot_wire("sandbox/agent/logs/process-*.log (agent artifact, concatenated in time order)",
                                texts, replies_only=which == SOURCE_WIRE_RPC)
        if which == SOURCE_WIRE_RPC:
            rpc = read(RPC_LOG)
            src.rpc = (read_copilot(f"{RPC_LOG} (agent artifact)", rpc, gateway_agent_calls(read(GATEWAY_LOG)))
                       if rpc is not None else Source(RPC_LOG))
        return src
    text = read(RPC_LOG)
    if text is None:
        return None
    gateway = gateway_agent_calls(read(GATEWAY_LOG)) if which == SOURCE_RPC else None
    return read_copilot(f"{RPC_LOG} (agent artifact)", text, gateway)


def read_line_source(r: Run, engine: str | None, text: str) -> Source | None:
    reader = {"claude": read_claude, "openai": read_openai, "google": read_google}.get(engine)
    return reader(agent_log(r), text) if reader else None


def load_source(r: Run) -> Source | None:
    if r.engine == "copilot":
        return load_copilot_source(r)
    text = read_agent_log(r)
    return read_line_source(r, r.engine, text) if text is not None else None


# --------------------------------------------------------------------------- checks

def check_completeness_and_fidelity(r: Run):
    src, traj = r.source, r.traj
    t_actions = [a for _, a in traj.actions]

    if r.engine == "google":  # no ids: compare positionally
        ok = len(src.calls) == len(t_actions)
        r.add("completeness", PASS if ok else FAIL,
              f"{len(src.calls)} call(s) in source, {len(t_actions)} action(s) in trajectory")
        bad = [i for i, (c, a) in enumerate(zip(src.calls, t_actions))
               if c.tool != a.get("tool") or canon(c.args) != canon(a.get("content"))]
        r.add("fidelity", FAIL if bad else PASS, f"{len(bad)} action(s) differ" if bad else "all actions equal")
        return

    # Keyed by (id, n), see _nth: a trajectory that repeats an id more often than the source
    # does shows up as extra.
    src_keys = _nth(c.id for c in src.calls)
    t_keys = _nth(a.get("call_id") for a in t_actions)
    src_set, t_set = set(src_keys), set(t_keys)
    missing = {k for k in src_keys if k not in t_set}
    extra = [k for k in t_keys if k not in src_set]
    if src.rpc is not None:
        # wire-responses+rpc: a gateway call no logged reply asked for keeps its
        # copilot-N id, and is accounted for if the transcript has it.
        rpc_ids = {c.id for c in src.rpc.calls}
        extra = [k for k in extra if k[0] not in rpc_ids]
    repeated = sum(1 for _, n in src_keys if n == 1)
    detail = f"{len(src_keys)} call(s) in source, {len(t_keys)} action(s) in trajectory"
    if repeated:
        detail += f" ({repeated} id(s) recur in the source, matched by occurrence)"
    problems = []
    if missing:
        lines = [c.line for c, k in zip(src.calls, src_keys) if k in missing]
        problems.append(f"{len(missing)} missing (source lines {_lines(lines)})")
    if extra:
        problems.append(f"{len(extra)} not in source: {', '.join(str(k[0]) for k in extra[:5])}")
    r.add("completeness", FAIL if problems else PASS, "; ".join([detail] + problems))

    by_key = dict(zip(src_keys, src.calls))
    differ = []
    for a, k in zip(t_actions, t_keys):
        c = by_key.get(k)
        if c and (c.tool != a.get("tool") or canon(c.args) != canon(a.get("content"))):
            differ.append(c.line)
    order_ok = [k for k in t_keys if k in by_key] == [k for k in src_keys if k in t_set]

    if r.engine == "copilot" and r.copilot_source not in COPILOT_ID_SOURCES:
        # No ids on replies: compare them as a multiset of (content, is_error).
        want = Counter((canon(p.content), p.is_error) for p in (src.rpc or src).replies)
        have = Counter((canon(x.get("content")), bool(x.get("is_error"))) for _, x in traj.results)
        reply_diff = sum((want - have).values()) + sum((have - want).values())
    else:
        reply_diff = 0
        for (_, x), p in zip(traj.results, _matched_replies(src, traj)):
            if p is None or canon(p.content) != canon(x.get("content")) or p.is_error != bool(x.get("is_error")):
                reply_diff += 1
        reply_diff += max(0, len(src.replies) - len(traj.results))

    problems = []
    if differ:
        problems.append(f"{len(differ)} action(s) differ from source (lines {_lines(differ)})")
    if not order_ok:
        problems.append("actions are not in source order")
    if reply_diff:
        problems.append(f"{reply_diff} result(s) differ or are unmatched "
                        f"({len((src.rpc or src).replies)} in source, {len(traj.results)} in trajectory)")
    r.add("fidelity", FAIL if problems else PASS,
          "; ".join(problems) or f"{len(t_actions)} action(s) and {len(traj.results)} result(s) equal the source")


def check_pairing(r: Run):
    src, traj = r.source, r.traj
    if r.engine == "google":
        r.add("pairing", SKIP, "the Gemini format carries no call ids")
        return

    if r.engine != "copilot" or r.copilot_source in COPILOT_ID_SOURCES:
        # Keyed by (id, n), see _nth: each result must sit with the call its source reply answers.
        action_iter = dict(zip(_nth(a.get("call_id") for _, a in traj.actions), (i for i, _ in traj.actions)))
        call_of = {id(p): k for p, k in zip(src.replies, _answered(src.calls, src.replies))}
        wrong = []
        for index, ((i, x), p) in enumerate(zip(traj.results, _matched_replies(src, traj))):
            r.result_lines[index] = p.line if p else None
            key = call_of[id(p)] if p else (x.get("call_id"), 0)
            if action_iter.get(key) != i:
                wrong.append(p.line if p else None)
        r.add("pairing", FAIL if wrong else PASS,
              f"{len(wrong)} result(s) not in their call's step (source lines {_lines(wrong)})" if wrong
              else f"all {len(traj.results)} result(s) sit with their call (by id)")
        return

    # Copilot from rpc: find each source reply's trajectory result by content,
    # read its call_id. For wire-responses+rpc that id is the model's, so the
    # call the reply must answer is compared by name and arguments instead.
    rpc = src.rpc or src
    rpc_calls = {c.id: c for c in rpc.calls}
    actions = {a.get("call_id"): a for _, a in traj.actions}

    def answers(got: str, expected: str) -> bool:
        if src.rpc is None or got == expected:
            return got == expected
        want, action = rpc_calls.get(expected), actions.get(got)
        return (want is not None and action is not None
                and action.get("tool") in (f"{want.server}-{want.tool}", want.tool)
                and _redacted_equal(want.args, action.get("content")))

    unused = {}
    for index, (_, x) in enumerate(traj.results):
        unused.setdefault((canon(x.get("content")), bool(x.get("is_error"))), []).append(index)
    grades, wrong = Counter(), []
    for p in rpc.replies:
        grades[p.grade] += 1
        slot = unused.get((canon(p.content), p.is_error))
        if not slot:
            continue
        index = slot.pop(0)
        r.result_lines[index] = p.line
        r.result_grades[index] = p.grade
        got = traj.results[index][1].get("call_id")
        if p.expected and not answers(got, p.expected):
            wrong.append(f"line {p.line}: {got} should be {p.expected}")
    summary = ", ".join(f"{g} {grades[g]}" for g in (EXACT, ERROR_NAMED, ARGUMENT_MATCH, AMBIGUOUS) if grades[g])
    if wrong:
        r.add("pairing", FAIL, f"{len(wrong)} determinable pairing(s) wrong: {'; '.join(wrong[:3])} ({summary})")
    elif grades[AMBIGUOUS]:
        r.add("pairing", WARN, f"{grades[AMBIGUOUS]} pairing(s) can't be told from the stream ({summary})")
    else:
        r.add("pairing", PASS, summary or "no results")


def check_thoughts(r: Run):
    if r.engine == "copilot" and r.copilot_source in (SOURCE_RPC, None):
        r.add("thoughts", SKIP, "the MCP transcript carries no reasoning")
        return
    thinking = [it.get("thinking") or "" for it in r.traj.iterations.get("iterations") or []]
    cursor, missing, out_of_order = 0, [], 0
    for text, line in r.source.thoughts:
        text = text.strip()
        if not text:
            continue
        hit = next((i for i in range(cursor, len(thinking)) if text in thinking[i]), None)
        if hit is None:
            hit = next((i for i in range(0, cursor) if text in thinking[i]), None)
            if hit is not None:
                out_of_order += 1
        if hit is None:
            missing.append(line)
        else:
            cursor = max(cursor, hit)
    total = sum(1 for t, _ in r.source.thoughts if t.strip())
    if missing:
        r.add("thoughts", FAIL, f"{len(missing)} of {total} block(s) in no thought (source lines {_lines(missing)})")
    elif out_of_order:
        r.add("thoughts", WARN, f"{out_of_order} of {total} block(s) out of order")
    else:
        r.add("thoughts", PASS, f"all {total} thinking/text block(s) present, in order")


def check_dropped_input(r: Run):
    src = r.source
    notes = []
    if src.multiline_blocks:
        notes.append(f"{src.multiline_blocks} multi-line JSON block(s), not events")
    if src.malformed_other:
        notes.append(f"{src.malformed_other} other non-JSON line(s) starting with '{{'")
    if src.ignored_types:
        notes.append("event types with no step: " + ", ".join(f"{k} {v}" for k, v in src.ignored_types.most_common(6)))
    problems = []
    if src.malformed_events:
        # GitHub masks secrets in job logs after the fact, and a mask that eats the
        # backslash of an escaped quote (`\"***"`) leaves the line invalid JSON.
        masked = sum(1 for n in src.malformed_events if "***" in src.lines[n - 1])
        cause = f"{masked} contain GitHub's *** secret mask" if masked else "likely truncated"
        problems.append(f"{len(src.malformed_events)} event line(s) don't parse, {cause} "
                        f"(lines {_lines(src.malformed_events)})")
    if r.engine in ("claude", "openai") or r.copilot_source in COPILOT_ID_SOURCES:
        answered = set(_answered(src.calls, src.replies))
        unanswered = [c.line for c, k in zip(src.calls, _nth(c.id for c in src.calls)) if k not in answered]
        if unanswered:
            notes.append(f"{len(unanswered)} call(s) with no result in the source (lines {_lines(unanswered)})")
    if r.engine in LINE_ENGINES:
        sniffed = Counter({k: v for k, v in src.sniffed.items() if k})
        if sniffed and sniffed.most_common(1)[0][0] != r.engine:
            problems.append(f"latched as {r.engine} but most lines sniff as {sniffed.most_common(1)[0][0]} ({dict(sniffed)})")
    if r.engine == "copilot":
        rpc = src.rpc or src
        if rpc.guard_calls:
            notes.append(f"{rpc.guard_calls} gateway guard call(s) in {RPC_LOG}, not the agent's, left out")
        if rpc.unattributed:
            notes.append(f"{rpc.unattributed} response(s) with nothing in flight, dropped")
        if rpc.non_call_answers:
            problems.append(f"{len(rpc.non_call_answers)} non-tools/call response(s) attributed to a call "
                            f"(lines {_lines(rpc.non_call_answers)})")
        if src.mask_repaired:
            notes.append(f"{len(src.mask_repaired)} process-log block(s) read after restoring the backslash "
                         f"a ****** secret mask ate (lines {_lines(src.mask_repaired)})")
        if r.copilot_source == SOURCE_WIRE_RPC and src.skipped_requests:
            # The parser takes the requests when they yield a call; a replies-only
            # trajectory beside readable requests means it skipped the better record.
            problems.append(f"{len(src.skipped_requests)} logged request(s) with the outputs, but the trajectory "
                            f"came from the replies only (lines {_lines(src.skipped_requests)})")
        if r.copilot_source == SOURCE_WIRE_RPC:
            answered = {x.get("call_id") for _, x in r.traj.results}
            builtin = [c.line for c in src.calls if c.id not in answered]
            if builtin:
                notes.append(f"{len(builtin)} call(s) with no result: the replies-only log has no outputs, "
                             f"and only MCP calls get one from {RPC_LOG}")
    r.add("dropped-input", WARN if problems else PASS, "; ".join(problems + notes) or "nothing dropped")


def _flatten(items):
    trimmed = [{k: v for k, v in item.items() if k != "call_id"} for item in items]
    return None if not trimmed else trimmed[0] if len(trimmed) == 1 else trimmed


def check_flattening(r: Run):
    expected = [{"thought": it.get("thinking"), "action": _flatten(it.get("actions") or []),
                 "result": _flatten(it.get("results") or [])}
                for it in r.traj.iterations.get("iterations") or []]
    stored = r.traj.data.get("trajectory") or []
    bad = [i for i, (a, b) in enumerate(zip(expected, stored)) if canon(a) != canon(b)]
    if len(expected) != len(stored) or bad:
        r.add("flattening", FAIL, f"{len(stored)} step(s) vs {len(expected)} iteration(s); "
                                  f"{len(bad)} differ (first: step {bad[0] + 1 if bad else '-'})")
    else:
        r.add("flattening", PASS, f"{len(stored)} step(s) = iterations")


def _audit(r: Run):
    audit = _load_json(r.run_dir / "summary" / f"run_{r.run_name}_{r.run_id}_gh_summary.json")
    return audit if isinstance(audit, dict) else None


def _safe_outputs(r: Run) -> list:
    import zipfile
    for archive in sorted((r.run_dir / "artifacts").glob(f"artifact_{r.run_id}_safe-outputs-items_*.zip")):
        try:
            with zipfile.ZipFile(archive) as zf:
                raw = zf.read("safe-output-items.jsonl").decode("utf-8")
            return [json.loads(line) for line in raw.splitlines() if line.strip()]
        except (KeyError, zipfile.BadZipFile, ValueError):
            continue
    return []


def check_output(r: Run):
    audit = _audit(r)
    if audit is not None:
        expected, origin = audit.get("created_items", []), "gh audit created_items"
    else:
        expected, origin = _safe_outputs(r), "safe-outputs-items artifact"
    stored = r.traj.data.get("output")
    problems = []
    if canon(stored) != canon(expected):
        problems.append(f"output ({len(stored or [])} item(s)) differs from the {origin} ({len(expected)})")
    tools = [str(a.get("tool") or "").replace("-", "_") for _, a in r.traj.actions]
    # Agents emit safe outputs either as an MCP tool (`mcp__safeoutputs__add_comment`,
    # Copilot's bare `add_comment`) or through the `safeoutputs <type>` CLI bridge
    # inside a shell call, so both count as the call behind an item.
    shell = "\n".join(canon(a.get("content")) for _, a in r.traj.actions)

    def backed(kind: str) -> bool:
        name = kind.replace("-", "_")
        return (any(t.endswith(name) for t in tools)
                or re.search(rf"safeoutputs\s+{re.escape(kind)}\b", shell) is not None)

    items = [i for i in stored or [] if isinstance(i, dict) and i.get("type")]
    by_workflow = [i["type"] for i in items if i["type"] in WORKFLOW_ITEM_TYPES]
    unbacked = [i["type"] for i in items if i["type"] not in WORKFLOW_ITEM_TYPES and not backed(str(i["type"]))]
    status = FAIL if problems else WARN if unbacked else PASS
    if unbacked:
        problems.append(f"no matching safe-output call for: {', '.join(unbacked[:5])}")
    notes = [f"{len(by_workflow)} {'/'.join(sorted(set(by_workflow)))} item(s) not matchable by name"] if by_workflow else []
    ok = [f"{len(stored or [])} item(s), equal to the {origin}, each with its call"]
    r.add("output", status, "; ".join((problems or ok) + notes))


def check_turns(r: Run):
    if r.engine != "claude":
        return
    finals = r.source.finals
    if not finals:
        r.add("turns", WARN, "no result event in the log (session cut off?)")
        return
    turns = sum(e.get("num_turns") or 0 for e, _ in finals)
    detail = (f"{len(finals)} result event(s), num_turns total {turns}; {len(r.source.assistant_ids)} distinct "
              f"assistant message(s); {len(r.traj.iterations.get('iterations') or [])} iteration(s)")
    stored_final = (r.traj.iterations.get("final") or {}).get("content")
    if canon(stored_final) != canon(finals[-1][0]):
        r.add("turns", FAIL, detail + "; stored final is not the last result event")
    elif len(finals) > 1:
        r.add("turns", WARN, detail + f"; the session restarted, and `final` keeps only the last of {len(finals)}")
    else:
        r.add("turns", INFO, detail)


def check_copilot_cross_source(r: Run):
    """The record used, then the others the artifact has, as second opinions.

    rpc: every MCP call the agent made (guard calls aside) must be a
    trajectory action of that tool with those arguments, or have been run
    through a shell bridge (`github search_issues ...` in a bash call).
    wire: when the session log was used, the full-request log (if any) must
    hold the same calls, arguments and results."""
    which = r.copilot_source
    if which is None:
        r.add("copilot-source", WARN, "extracted before the extractor chose between Copilot records "
                                      "(rpc only, guard calls included): re-extract with the miner's "
                                      "misc/reextract_copilot_sources.py")
        return
    r.add("copilot-source", INFO, which)
    if which == SOURCE_RPC:
        r.add("cross-source", SKIP, "the MCP transcript is the only record of this run")
        return
    read = lambda name: read_member(r, name)  # noqa: E731
    problems, notes, status = [], [], PASS

    rpc_text = read(RPC_LOG)
    if rpc_text is not None:
        rpc = read_copilot(RPC_LOG, rpc_text, gateway_agent_calls(read(GATEWAY_LOG)))
        unused = [a for _, a in r.traj.actions]
        shell = "\n".join(canon(a.get("content")) for a in unused)
        missing, via_shell = [], 0
        for c in rpc.calls:
            hit = next((a for a in unused if a.get("tool") in (f"{c.server}-{c.tool}", c.tool)
                        and _redacted_equal(c.args, a.get("content"))), None)
            if hit is not None:
                unused.remove(hit)
            elif re.search(rf"\b{re.escape(str(c.tool))}\b", shell):
                via_shell += 1
            else:
                missing.append(c.line)
        if missing:
            status = WARN
            problems.append(f"{len(missing)} of {len(rpc.calls)} agent MCP call(s) in {RPC_LOG} match no action "
                            f"(lines {_lines(missing)})")
        else:
            notes.append(f"all {len(rpc.calls)} agent MCP call(s) in {RPC_LOG} are actions"
                         + (f" ({via_shell} through a shell bridge)" if via_shell else ""))
        if rpc.guard_calls:
            notes.append(f"{rpc.guard_calls} guard call(s) there correctly left out")

    if which == SOURCE_SESSION:
        texts = sorted((read(n) or "" for n in agent_members(r) if PROCESS_LOG.match(n)), key=_first_stamp)
        wire = read_copilot_wire("process log", texts) if texts else None
        if wire is not None and wire.calls:
            t_actions = {a.get("call_id"): a for _, a in r.traj.actions}
            t_results = {x.get("call_id"): x for _, x in r.traj.results}
            gone = [c.line for c in wire.calls if c.id not in t_actions]
            differ = [c.line for c in wire.calls if c.id in t_actions and
                      (c.tool != t_actions[c.id].get("tool") or canon(c.args) != canon(t_actions[c.id].get("content")))]
            out_differ = [p.line for p in wire.replies if p.id in t_results
                          and canon(p.content) != canon(t_results[p.id].get("content"))]
            if gone or differ:
                status = FAIL
                problems.append(f"process log: {len(gone)} call(s) missing, {len(differ)} differ")
            if out_differ and r.copilot_results_source == SOURCE_WIRE:
                status = FAIL  # the results were meant to be the process log's
                problems.append(f"{len(out_differ)} result(s) differ from the process log they were taken from "
                                f"(lines {_lines(out_differ)})")
            elif out_differ:
                # The session keeps a short display copy of failed calls'
                # outputs (and apply_patch's diff); the extractor now takes the
                # process log's, so this trajectory predates that.
                status = status if status == FAIL else WARN
                problems.append(f"{len(out_differ)} result(s) read differently in the process log, which holds "
                                f"what the model was sent (lines {_lines(out_differ)}): re-extract with the miner's "
                                f"misc/reextract_copilot_sources.py")
            if not (gone or differ or out_differ):
                notes.append(f"all {len(wire.calls)} call(s) in the process log match by id"
                             + (", results taken from it" if r.copilot_results_source else ""))
    r.add("cross-source", status, "; ".join(problems + notes) or "no other record in the artifact")


def check_failed_calls(r: Run):
    """Which tool calls failed: by the source's own error flag, or where it has none
    (Copilot process logs, OpenAI, Gemini) by source_parts.failure's markers. It
    describes the run, not the parser, so it is info; fidelity already checks
    that the trajectory's is_error matches the source's flag."""
    src = r.source.rpc or r.source
    by_id = {c.id: c for c in src.calls if c.id}
    failed = []
    for index, p in enumerate(src.replies):
        reason = source_parts.failure(p.content, p.is_error)
        if not reason:
            continue
        if r.engine == "google":  # no ids: the nth reply answers the nth call
            call = src.calls[index] if index < len(src.calls) else None
        else:
            call = by_id.get(p.id or p.expected)
        failed.append({"tool": call.tool if call else None, "call_id": p.id or p.expected,
                       "line": p.line, "reason": reason, "flagged": p.is_error})
    r.failures = failed
    if not failed:
        r.add("failed-calls", INFO, f"none of {len(src.replies)} result(s) is a failed call")
        return
    flagged = sum(1 for f in failed if f["flagged"])
    shown = "; ".join(f"{f['tool'] or '?'} (line {f['line']}): {f['reason']}" for f in failed[:8])
    more = f"; and {len(failed) - 8} more" if len(failed) > 8 else ""
    r.add("failed-calls", INFO, f"{len(failed)} of {len(src.replies)} call(s) failed ({flagged} flagged by the "
                                f"source, {len(failed) - flagged} inferred from the output): {shown}{more}")


def check_cross_source(r: Run):
    if r.engine == "copilot":
        check_copilot_cross_source(r)
        return
    if r.engine != "claude":
        return
    text = read_member(r, SESSION_LOG)
    if text is None:
        r.add("cross-source", SKIP, f"no {SESSION_LOG} in the agent artifact")
        return
    calls, results = read_session(text)
    t_actions = dict(zip(_nth(a.get("call_id") for _, a in r.traj.actions), (a for _, a in r.traj.actions)))
    t_results = dict(zip(_nth(x.get("call_id") for _, x in r.traj.results), (x for _, x in r.traj.results)))
    missing = [i for i in calls if i not in t_actions]
    differ = [i for i, b in calls.items() if i in t_actions and canon(b.get("input")) != canon(t_actions[i].get("content"))]
    no_result = [i for i in results if i not in t_results]
    extra = [i for i in t_actions if i not in calls]
    problems = []
    if missing:
        problems.append(f"{len(missing)} call(s) in {SESSION_LOG} missing from the trajectory")
    if no_result:
        problems.append(f"{len(no_result)} result(s) in {SESSION_LOG} missing from the trajectory")
    if differ:
        problems.append(f"{len(differ)} call(s) with different arguments")
    status = FAIL if problems else WARN if extra else PASS
    if extra:
        problems.append(f"{len(extra)} trajectory call(s) not in {SESSION_LOG}")
    r.add("cross-source", status, "; ".join(problems) or f"all {len(calls)} call(s) and {len(results)} result(s) match {SESSION_LOG}")


def check_no_trajectory(r: Run, text: str):
    """A run with an agent log and no trajectory: everything the extractor reads
    from should hold nothing it keeps (it writes a trajectory for any step)."""
    found, looked = [], []
    if r.engine in LINE_ENGINES:
        src = read_line_source(r, r.engine, text)
        r.source = src
        looked.append(f"the job log's {r.engine} stream ({sum(src.sniffed.values()) - src.sniffed[None]} event line(s))")
        kept = [f"{n} {what}" for n, what in ((len(src.calls), "tool call(s)"), (len(src.thoughts), "text block(s)"),
                                              (len(src.finals), "final(s)")) if n]
        if kept:
            found.append(f"the job log's {r.engine} stream has {', '.join(kept)}")
    else:
        looked.append("the job log (no model events)")
    # The extractor falls back to the agent artifact for any run whose job log gave no steps.
    has_artifact = has_agent_artifact(r)
    if not has_artifact:
        looked.append("no agent artifact")
    else:
        before = len(looked)
        for which in COPILOT_RECORDS:
            r.copilot_source, r.copilot_results_source = which, None
            try:
                src = load_copilot_source(r)
            finally:
                r.copilot_source = None
            if src is None:
                continue
            guards = f", {src.guard_calls} gateway guard call(s) left out" if src.guard_calls else ""
            looked.append(f"Copilot {which} ({len(src.calls)} call(s){guards})")
            if src.calls:
                found.append(f"the Copilot {which} record has {len(src.calls)} tool call(s), first "
                             f"{src.calls[0].tool} at line {src.calls[0].line}")
                r.source = r.source or src
        if len(looked) == before:
            looked.append("the agent artifact (none of the Copilot records in it)")
    if found:
        r.add("no-trajectory", FAIL, "no trajectory was written, but " + "; ".join(found))
    elif not has_artifact and r.engine not in LINE_ENGINES:
        r.add("no-trajectory", WARN, "no agent artifact to look in, so whether the agent made calls can't be told")
    else:
        r.add("no-trajectory", PASS, "nothing to extract in " + ", ".join(looked))


def _reextract(r: Run, scratch: Path) -> tuple[Any, Any] | None:
    """Re-extract with the parser into a scratch dir: the fresh trajectory.json
    and trajectory_iterations.json, None (and a skip) with no log."""
    audit = _audit(r)
    status, conclusion, created = r.run.get("status"), r.run.get("conclusion"), None
    if audit is not None:
        overview = audit.get("overview") or {}
        status = overview.get("status") or status
        conclusion = overview.get("conclusion") or conclusion
        created = audit.get("created_items", [])
    text = read_agent_log(r)
    if text is None:
        r.add("determinism", SKIP, "no agent log to re-extract from")
        return None
    out = scratch / f"{r.run_id}" / "trajectory.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    extractor = TrajectoryExtractor(text, repo_owner=r.owner, repo_name=r.repo, workflow_name=r.run_name,
                                    display_name=r.run.get("name") or "",
                                    run_id=str(r.run_id), status=status, conclusion=conclusion,
                                    created_items=created)
    extractor.out_path = str(out)  # write the copy into scratch, never over the stored one
    extractor.extract_trajectory()
    return _load_json(out), _load_json(out.with_name("trajectory_iterations.json"))


def check_determinism(r: Run, scratch: Path):
    """Re-extract with the parser into a scratch dir and diff."""
    if (fresh_files := _reextract(r, scratch)) is None:
        return
    fresh, fresh_it = fresh_files
    if r.no_trajectory:
        if fresh is None:
            r.add("determinism", PASS, "the parser extracts nothing either")
        else:
            fix = " (the miner's misc/reextract_copilot_sources.py)" if fresh.get("engine") == "copilot" else ""
            r.add("determinism", WARN, f"the parser extracts {len(fresh.get('trajectory') or [])} "
                                       f"{fresh.get('engine')} step(s): mined by an older parser?{fix}")
    elif fresh is None:
        r.add("determinism", FAIL, "the parser extracts nothing from this source")
    elif (canon(fresh_it) == canon(r.traj.iterations)
          and (lacking := [k for k in fresh if k not in r.traj.data])
          and canon({k: v for k, v in fresh.items() if k not in lacking}) == canon(r.traj.data)):
        # Same trajectory, written before the extractor added these keys.
        scripts = {"repo_owner": "add_trajectory_repo.py", "repo_name": "add_trajectory_repo.py",
                   "sources": "add_trajectory_sources.py", "workflow_name": "add_trajectory_workflow.py"}
        fix = sorted({f"misc/{scripts[k]}" for k in lacking if k in scripts})
        r.add("determinism", WARN, f"identical but for key(s) the extractor now adds: {', '.join(lacking)}"
                                   + (f" (the miner's {' and '.join(fix)})" if fix else ""))
    elif canon(fresh) != canon(r.traj.data) or canon(fresh_it) != canon(r.traj.iterations):
        steps = len(fresh.get("trajectory") or [])
        r.add("determinism", WARN, f"the parser writes something else ({steps} step(s) vs "
                                   f"{len(r.traj.data.get('trajectory') or [])}): mined by an older parser?")
    else:
        r.add("determinism", PASS, "re-extraction is identical")


def _determinism(r: Run, scratch: Path):
    try:
        check_determinism(r, scratch)
    except Exception as exc:
        r.add("determinism", FAIL, f"re-extraction crashed: {exc!r}")


def validate_no_trajectory(r: Run, text: str, scratch: Path):
    r.no_trajectory = True
    r.engine = guess_engine(r, text)
    try:
        check_no_trajectory(r, text)
    except Exception as exc:
        r.add("no-trajectory", FAIL, f"check crashed: {exc!r}")
    _determinism(r, scratch)


def validate(r: Run, scratch: Path):
    if not (r.run_dir / "trajectory" / "trajectory.json").is_file():
        text = read_agent_log(r)
        if text is None:
            r.add("load", FAIL, "no trajectory and no agent log: nothing was retrieved for this run")
        else:
            validate_no_trajectory(r, text, scratch)
        return
    r.traj = load_traj(r.run_dir)
    if r.traj is None:
        r.add("load", FAIL, "trajectory.json or trajectory_iterations.json unreadable")
        return
    r.engine = r.traj.data.get("engine")
    if r.engine == "copilot":
        r.copilot_source = copilot_source_of(r.traj)
        r.copilot_results_source = copilot_results_source_of(r.traj)
    r.source = load_source(r)
    if r.source is None:
        r.add("load", FAIL, f"no readable source for engine {r.engine!r}")
        return
    for check in (check_completeness_and_fidelity, check_pairing, check_thoughts, check_dropped_input,
                  check_flattening, check_output, check_turns, check_cross_source, check_failed_calls):
        try:
            check(r)
        except Exception as exc:  # a check crashing is itself a finding, not a reason to stop
            r.add(check.__name__.removeprefix("check_"), FAIL, f"check crashed: {exc!r}")
    _determinism(r, scratch)


# --------------------------------------------------------------------------- report

CSS = """
:root{--bg:#fff;--fg:#1d1d1f;--mut:#6e6e73;--line:#e3e3e8;--card:#f7f7f9;--pass:#1a7f37;--warn:#9a6700;--fail:#cf222e;--code:#f0f0f3}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--fg:#e8e8ea;--mut:#9a9aa0;--line:#2c2c30;--card:#1c1c1f;--pass:#4ac26b;--warn:#d4a72c;--fail:#ff7b72;--code:#232327}}
body{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif;margin:0;padding:16px;max-width:1400px}
h1{font-size:20px}h2{font-size:16px;margin:0}a{color:inherit}
.run{border:1px solid var(--line);border-radius:8px;margin:20px 0;background:var(--card)}
.run>header{padding:12px 14px;border-bottom:1px solid var(--line)}
.meta{color:var(--mut);font-size:12px;margin-top:4px}
.badge{font-weight:600;font-size:12px;padding:1px 6px;border-radius:4px;border:1px solid currentColor}
.pass{color:var(--pass)}.warn{color:var(--warn)}.fail{color:var(--fail)}.skip,.info{color:var(--mut)}
table{border-collapse:collapse;width:100%}td,th{border-top:1px solid var(--line);padding:6px 8px;vertical-align:top;text-align:left}
th{font-size:12px;color:var(--mut);font-weight:600}
.checks td:first-child{white-space:nowrap;width:120px}.checks td:nth-child(2){width:50px}
.steps td{width:32%}.steps td:first-child{width:36px;color:var(--mut)}
pre{margin:2px 0;white-space:pre-wrap;word-break:break-word;font:12px/1.4 ui-monospace,Consolas,monospace;background:var(--code);padding:4px 6px;border-radius:4px}
.tool{font-weight:600}.ln{color:var(--mut);font-size:11px}.err{color:var(--fail);font-size:11px}
details>summary{cursor:pointer;color:var(--mut);font-size:12px}
.wrap{overflow-x:auto}
"""


def _pre(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, indent=1, ensure_ascii=False)
    text = text or ""
    if len(text) <= PREVIEW_CHARS:
        return f"<pre>{html.escape(text)}</pre>"
    more = text[:FULL_CHARS] + ("\n... (truncated)" if len(text) > FULL_CHARS else "")
    return (f"<pre>{html.escape(text[:PREVIEW_CHARS])}...</pre>"
            f"<details><summary>show all {len(text):,} chars</summary><pre>{html.escape(more)}</pre></details>")


def _raw(src: Source, line: int | None) -> str:
    if not line or line > len(src.lines):
        return ""
    raw = src.lines[line - 1]
    return (f"<details><summary>source line {line}</summary>"
            f"<pre>{html.escape(raw[:FULL_CHARS])}</pre></details>")


def _failed_html(x: dict) -> str:
    """A trajectory result's failure badge: `is_error` when it has it, else what the output shows."""
    reason = source_parts.failure(x.get("content"), bool(x.get("is_error")))
    if not reason:
        return ""
    label = "error" if x.get("is_error") else "failed (inferred, no is_error)"
    return f' <span class=err title="{html.escape(reason)}">{label}: {html.escape(reason[:100])}</span>'


def _parts_html(r: Run) -> str:
    if r.parts is None:
        return f'<div class="meta">checked against: {html.escape(r.files_from or "-")} (sources not copied)</div>'
    files = "".join(
        f'<li><a href="{html.escape(r.parts_path("sources"))}/{html.escape(p)}">{html.escape(p)}</a> → '
        f'<a href="{html.escape(r.parts_path("intermediate"))}/{html.escape(p)}.jsonl">detected lines</a>: '
        f'{html.escape(", ".join(f"{n} {k}" for k, n in sorted(t.items())) or "none")}</li>'
        for p, t in r.parts.items())
    return (f'<div class="meta">checked against: {html.escape(r.files_from or "-")} · copied sources '
            f'(source_parts.py): {f"<ul>{files}</ul>" if files else "none found"}</div>')


def _run_html(r: Run) -> str:
    run_url = r.run.get("html_url") or f"https://github.com/{r.owner}/{r.repo}/actions/runs/{r.run_id}"
    out = [f'<section class="run" id="r{r.run_id}"><header><h2>{html.escape(r.label)} '
           f'<span class="badge {r.status}">{r.status.upper()}</span></h2>'
           f'<div class="meta">{html.escape(r.run.get("path") or "")} · {html.escape(r.run_name)} · '
           f'engine {html.escape(str(r.engine))} · {html.escape(str(r.run.get("conclusion")))} · '
           f'<a href="{html.escape(run_url)}">run on GitHub</a> · source '
           f'{html.escape(r.source.path if r.source else "-")} · {html.escape(_shown(r.run_dir))}</div>'
           f'{_parts_html(r)}</header>']
    out.append('<div class="wrap"><table class="checks">')
    for name, status, detail in r.checks:
        out.append(f'<tr><td>{name}</td><td class="{status}">{status}</td><td>{html.escape(detail)}</td></tr>')
    out.append("</table></div>")
    if not (r.traj and r.source):
        return "\n".join(out) + "</section>"

    src = r.source
    line_by_key = {k: c.line for c, k in zip(src.calls, _nth(c.id for c in src.calls))}
    # Source line per trajectory action, in the order the loop below walks them.
    action_lines = iter([line_by_key.get(k) for k in _nth(a.get("call_id") for _, a in r.traj.actions)])
    thought_lines = src.thoughts
    result_at = {}
    for index, (i, x) in enumerate(r.traj.results):
        result_at.setdefault(i, []).append((index, x))
    out.append('<details open><summary>steps</summary><div class="wrap"><table class="steps">'
               "<tr><th>#</th><th>thought</th><th>action</th><th>result</th></tr>")
    for i, it in enumerate(r.traj.iterations.get("iterations") or []):
        thought = it.get("thinking") or ""
        lines = [ln for t, ln in thought_lines if t.strip() and t.strip() in thought] if thought else []
        cells = [f'<td>{i + 1}</td><td>{_pre(thought) if thought else ""}'
                 f'{f"<div class=ln>source lines {_lines(lines)}</div>" if lines else ""}</td>']
        acts = []
        for a in it.get("actions") or []:
            ln = next(action_lines, None)
            acts.append(f'<div class="tool">{html.escape(str(a.get("tool")))} '
                        f'<span class="ln">{html.escape(str(a.get("call_id") or ""))}</span></div>'
                        f'{_pre(a.get("content"))}{_raw(src, ln)}')
        cells.append(f"<td>{''.join(acts)}</td>")
        ress = []
        for index, x in result_at.get(i, []):
            ln = r.result_lines.get(index)
            grade = r.result_grades.get(index)
            ress.append(f'<div class="tool">{html.escape(str(x.get("tool") or ""))} '
                        f'<span class="ln">{html.escape(str(x.get("call_id") or ""))}'
                        f'{f" · pairing {grade}" if grade else ""}</span>'
                        f'{_failed_html(x)}</div>'
                        f'{_pre(x.get("content"))}{_raw(src, ln)}')
        cells.append(f"<td>{''.join(ress)}</td>")
        out.append(f"<tr>{''.join(cells)}</tr>")
    out.append("</table></div></details></section>")
    return "\n".join(out)


def write_report(report_dir: Path, runs: list[Run], meta: dict):
    report_dir.mkdir(parents=True, exist_ok=True)
    counts = Counter(r.status for r in runs)
    index = "".join(f'<li><a href="#r{r.run_id}">{html.escape(r.label)}</a> '
                    f'[{html.escape(str(r.engine))}{", no trajectory" if r.no_trajectory else ""}] <span class="{r.status}">{r.status}</span></li>' for r in runs)
    page = (f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width,initial-scale=1'><title>Trajectory validation</title>"
            f"<style>{CSS}</style></head><body><h1>Trajectory validation</h1>"
            f"<div class='meta'>{html.escape(meta['root'])} · seed {meta['seed']} · {len(runs)} run(s): "
            f"{', '.join(f'{k} {v}' for k, v in counts.items())} · {meta['created']}</div>"
            f"<ul>{index}</ul>" + "\n".join(_run_html(r) for r in runs) + "</body></html>")
    (report_dir / "report.html").write_text(page, encoding="utf-8")

    with open(report_dir / "checks.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["owner", "repo", "run_id", "engine", "check", "status", "detail"])
        for r in runs:
            for name, status, detail in r.checks:
                w.writerow([r.owner, r.repo, r.run_id, r.engine, name, status, detail])
    with open(report_dir / "review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["owner", "repo", "workflow_path", "run_id", "engine", "steps", "failed_calls", "auto_status",
                    "verdict", "notes"])
        for r in runs:
            steps = len(r.traj.data.get("trajectory") or []) if r.traj else 0 if r.no_trajectory else ""
            failed = len(r.failures) if r.failures is not None else ""
            w.writerow([r.owner, r.repo, r.run.get("path"), r.run_id, r.engine, steps, failed, r.status, "", ""])
    (report_dir / "sample.json").write_text(json.dumps(
        {**meta, "runs": [{"owner": r.owner, "repo": r.repo, "run_id": r.run_id,
                           "run_attempt": r.run.get("run_attempt"), "engine": r.engine,
                           "has_trajectory": not r.no_trajectory and r.traj is not None,
                           "status": r.status, "failed_calls": r.failures} for r in runs]}, indent=2),
        encoding="utf-8")


# --------------------------------------------------------------------------- CLI

def pick(root: Path, sample: int, seed: int) -> tuple[list[Run], int]:
    pool = candidates(root)
    random.Random(seed).shuffle(pool)
    runs = []
    for owner, repo, run, repo_dir in pool:  # lazily: only stat as many run dirs as needed
        r = make_run(owner, repo, run, repo_dir)
        if not (r.run_dir / "trajectory" / "trajectory.json").is_file() and agent_log(r) is None:
            continue  # no log to have extracted from: expired, never ran, or not retrieved
        runs.append(r)
        if len(runs) >= sample:
            break
    return runs, len(pool)


def main() -> int:
    root, target, seed = REFERENCE_DIR, REPLICA_DIR, SEED
    if not root.is_dir():
        print(f"No reference data at {root}.", file=sys.stderr)
        return 1
    # The parser finds a run's artifacts under its output root.
    paths.set_root(str(root))
    # It logs a warning per unrecognised line; with no file handler configured
    # those would land on the console during the re-extraction.
    logging.getLogger("extractor_logger").setLevel(logging.CRITICAL)

    runs, population = pick(root, SAMPLE, seed)
    if not runs:
        print(f"No runs with an agent log under {root}.", file=sys.stderr)
        return 1
    print(f"Validating {len(runs)} run(s) out of {population:,} in {_shown(root)} (seed {seed}).")

    created = datetime.now().strftime("%Y%m%d-%H%M%S")
    # The re-extracted copies go to a temp dir, deleted afterwards: never into data/.
    with tempfile.TemporaryDirectory(prefix="gaw-validate-") as scratch:
        for r in runs:
            # Copy the sources and their detected lines first: the checks then read the copy.
            copied = target / r.parts_path("sources")
            # data/replica is reused from one validation to the next: drop the run's earlier
            # copies, so a file the run no longer has (a renamed log) isn't read again.
            for stale in (copied, target / r.parts_path("intermediate")):
                shutil.rmtree(stale, ignore_errors=True)
            try:
                r.parts = source_parts.collect(r.run_dir, copied, target / r.parts_path("intermediate"))
            except Exception as exc:
                print(f"  {r.label}: could not copy its sources, reading them in place: {exc!r}", file=sys.stderr)
            load_files(r, copied if r.parts is not None else None)
            validate(r, Path(scratch))
            failed = [name for name, status, _ in r.checks if status == FAIL]
            warned = [name for name, status, _ in r.checks if status == WARN]
            extra = (f" failed: {', '.join(failed)}" if failed else "") + (f" warn: {', '.join(warned)}" if warned else "")
            if r.failures:
                extra += f" ({len(r.failures)} failed tool call(s))"
            print(f"  {r.label} [{r.engine}{', no trajectory' if r.no_trajectory else ''}] {r.status.upper()}{extra}")

    write_report(target, runs, {"root": _shown(root), "seed": seed, "sample": SAMPLE,
                                "created": created, "population": population})
    counts = Counter(r.status for r in runs)
    print(f"{counts[PASS]} pass, {counts[WARN]} warn, {counts[FAIL]} fail. "
          f"Report: {_shown(target / 'report.html')} (fill in review.csv as you go through it).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
