"""GitHub Copilot CLI runs, reconstructed from the agent artifact.

Copilot is the one engine that writes no model-event stream into the job log,
so it cannot be a line sniffer like the adapters in `trajectory_adapters` --
there is nothing in the text `extract_trajectory` iterates over for it to match
(see `misc/copilot_gaw.md`). Its trajectory has to come from the agent
artifact, which holds up to four records of the same session. They differ a
lot in what they prove, so `TrajectoryExtractor` takes the best one a run has,
in this order:

1. `agent-session.jsonl` (or the CLI's own `copilot-session-state/*/events.jsonl`):
   typed session events. Every tool call has the model's own call id on both
   its request and its completion, reasoning and messages included.
2. The CLI process log (`sandbox/agent/logs/process-*.log`) of newer CLI
   versions logs every request sent to the model in full ("Wire request", or
   in CLI 1.0.52 its bare `input` array, "Making responses request with
   input"), which is the whole conversation so far: calls and outputs tied by
   call id, reasoning, messages.
3. Older CLI versions log only the model's replies. Those still give every call
   the model made (with ids, reasoning and messages), but no outputs: the
   results of MCP calls come from the gateway transcript (4), and calls to the
   CLI's built-in tools (bash, view, edit) have none.
4. `mcp-logs/rpc-messages.jsonl`, the MCP gateway's transcript. It has every
   MCP call and response untruncated, but no reasoning, no built-in tool
   calls, and no usable ids (see `_claim`). It also has calls the model never
   made: the gateway's integrity guard looks up metadata (`search_repositories`,
   `pull_request_read method=get`) through the same servers, sometimes hundreds
   of times a run, and those requests are logged like any other.
   `gateway_calls` tells them apart using `mcp-gateway.log`, so they can be
   paired (they still take responses) and then left out.

Tool names are the ones the model saw: `github-list_issues`, not the MCP name
`list_issues`, except in source 4, which only has the latter.

When 1 is used and the run also has 2, results are taken from 2 wherever they
differ (`overlay_results`): the session log keeps only a display copy of some
outputs, failed calls above all.
"""
import json
import re
from bisect import bisect_right
from typing import Any, Iterator

from trajectory import TURN_END, Step, _maybe_json

SOURCE_SESSION = "agent-session"
SOURCE_WIRE = "wire-requests"
SOURCE_WIRE_RPC = "wire-responses+rpc"
SOURCE_RPC = "rpc"

SESSION_LOGS = ("agent-session.jsonl",)
SESSION_STATE_LOG = re.compile(r"^sandbox/agent/logs/copilot-session-state/[^/]+/events\.jsonl$")
PROCESS_LOG = re.compile(r"^sandbox/agent/logs/process-[^/]*\.log$")
RPC_LOG = "mcp-logs/rpc-messages.jsonl"
GATEWAY_LOG = "mcp-logs/mcp-gateway.log"

REDACTED = "[REDACTED]"


class CopilotAdapter:
    name = "copilot"

    # ------------------------------------------------------------------ 1. session events

    @classmethod
    def parse_session_log(cls, text: str) -> list[Step]:
        """Steps from Copilot's typed session events.

        `assistant.message` carries the reasoning, the text, and the tool
        requests of one model reply; `tool.execution_complete` the result, by
        `toolCallId`. `assistant.reasoning` is a projection of the message with
        the same `id`, so it only adds anything when the message lacked it.
        Subagent events (`parentToolCallId`) stay in, as Claude's do."""
        steps: list[Step] = []
        names: dict[str, str] = {}
        requested: set[str] = set()
        reasoned: set[str] = set()
        summaries: set = set()
        finals: dict = {}

        for event in cls._json_lines(text):
            kind, data = event.get("type"), event.get("data")
            if not isinstance(data, dict):
                continue
            if kind == "assistant.message":
                reasoning = data.get("reasoningText")
                if isinstance(reasoning, str) and reasoning.strip():
                    steps.append(Step("thinking", cls.name, content=reasoning, raw=event))
                    reasoned.add(event.get("id"))
                content = data.get("content")
                # After a task_complete call the CLI also posts its summary as
                # a message of its own; that is the same text, said once.
                if isinstance(content, str) and content.strip() and content not in summaries:
                    steps.append(Step("text", cls.name, content=content, raw=event))
                for request in data.get("toolRequests") or []:
                    if request.get("name") == cls.FINAL_TOOL:
                        arguments = request.get("arguments")
                        summaries.add(arguments.get("summary") if isinstance(arguments, dict) else arguments)
                    call_id = request.get("toolCallId")
                    requested.add(call_id)
                    steps.extend(cls._call_steps(call_id, request.get("name"), request.get("arguments"),
                                                 names, request))
            elif kind == "assistant.reasoning":
                content = data.get("content")
                if event.get("id") not in reasoned and isinstance(content, str) and content.strip():
                    steps.append(Step("thinking", cls.name, content=content, raw=event))
                    reasoned.add(event.get("id"))
            elif kind == "tool.execution_start":
                call_id = data.get("toolCallId")
                if call_id not in requested:  # never seen in practice, but not worth losing
                    names[call_id] = data.get("toolName")
                    requested.add(call_id)
                    steps.append(Step("action", cls.name, tool=data.get("toolName"),
                                      content=data.get("arguments"), call_id=call_id, raw=event))
            elif kind == "tool.execution_complete":
                call_id = data.get("toolCallId")
                if names.get(call_id) == cls.FINAL_TOOL:
                    continue
                result = data.get("result") if isinstance(data.get("result"), dict) else {}
                success = data.get("success", True) is not False
                content = result.get("content")
                if content is None and not success:
                    content = data.get("error")
                    if isinstance(content, dict):
                        content = content.get("message", content)
                steps.append(Step("result", cls.name, tool=names.get(call_id) or data.get("toolName"),
                                  content=content, is_error=not success, call_id=call_id, raw=event))
            elif kind == "session.result" and not data.get("parentToolCallId"):
                # The CLI writes the main session's result in more than one
                # event (accounting, then turns); subagents get their own.
                finals.update(data)

        if finals:
            steps.append(Step("final", cls.name, content=finals))
        return steps

    @staticmethod
    def overlay_results(steps: list[Step], wire_steps: list[Step]) -> int:
        """Give each session result the text the model was actually sent.

        The session log keeps a display copy of some outputs: a failed call
        only as its short `error.message` ("Path does not exist", where the
        model read "Path /tmp/... does not exist. Please provide a valid
        path."), an apply_patch as its diff. The process log's requests hold
        what went into the model's context, matched here by call id. `is_error`
        stays the session's: the request format has no error flag. Returns how
        many results changed."""
        sent = {s.call_id: s.content for s in wire_steps
                if s.kind == "result" and s.call_id is not None and s.content is not None}
        replaced = 0
        for step in steps:
            if step.kind == "result" and step.call_id in sent and sent[step.call_id] != step.content:
                step.content = sent[step.call_id]
                replaced += 1
        return replaced

    # ------------------------------------------------------------------ 2./3. the process log

    _LOG_LINE = re.compile(r"^(\S+Z) \[\w+\] (?:\[[^\]]*\] )?(.*)$")
    # Openers of a multi-line block: (suffix of the log line, opening char, closing line).
    # CLI 1.0.52 logs a request as the bare Responses-API `input` array
    # ("Making responses request with input: ["); later versions log the whole
    # request object ("Wire request: {"). Replies are a `{` on its own.
    WIRE_OPENERS = (("Wire request: {", "{", "}"),
                    ("Making responses request with input: [", "[", "]"))
    # The CLI masks secrets in its own log as `******`, and a mask that ends
    # right before an escaped quote eats its backslash (`\"Bearer \"` becomes
    # `\"******"`), which closes the JSON string early. See misc/ODD_BUGS.md.
    _MASKED_QUOTE = re.compile(r'(?<!\\)\*{3,}"')

    @classmethod
    def load_masked_json(cls, text: str) -> tuple[Any, int]:
        """(json.loads(text), masks repaired), or (None, 0) if it can't be read.

        Text that parses is returned as is. Otherwise the mask closest before
        the parse error gets its backslash back, and so on while each repair
        moves the error forward; only a text that then parses is accepted, so
        a block truncated for some other reason still comes back None."""
        repaired, floor = 0, -1
        while True:
            try:
                return json.loads(text), repaired
            except json.JSONDecodeError as error:
                candidates = [m for m in cls._MASKED_QUOTE.finditer(text, 0, error.pos + 1)
                              if m.end() - 1 > floor]
                if not candidates or repaired >= 1000:
                    return None, 0
                quote = candidates[-1].end() - 1
                text = text[:quote] + "\\" + text[quote:]
                floor, repaired = quote + 1, repaired + 1
            except ValueError:
                return None, 0

    @classmethod
    def wire_blocks(cls, text: str, stats: dict | None = None) -> list[tuple[str, dict]]:
        """Every model request and reply the CLI logged, as (timestamp, body).

        They are pretty-printed JSON spread over many lines: a request opens
        with one of `WIRE_OPENERS`, a reply with a `{` on its own (bare in some
        versions, timestamped in others) after a `response (Request-ID ...)` /
        `data:` header, and each closes with the first `}` (or `]`) at column
        0. A request logged as a bare `input` array comes back as
        `{"input": [...]}`. Anything else multi-line in the log (model info,
        tool lists) is skipped by the key check. `stats`, when given, counts
        `array-requests`, `mask-repaired` blocks and `unparsed` ones."""
        lines = text.split("\n")
        blocks, stamp, i = [], "", 0
        while i < len(lines):
            line = lines[i].rstrip("\r")
            match = cls._LOG_LINE.match(line)
            if match:
                stamp, body = match.group(1), match.group(2)
            else:
                body = line
            opener = ("{", "}") if body == "{" else next(
                ((o, c) for suffix, o, c in cls.WIRE_OPENERS if body.endswith(suffix)), None)
            if opener:
                j = i + 1
                while j < len(lines) and lines[j].rstrip("\r") != opener[1]:
                    j += 1
                obj, repaired = cls.load_masked_json(opener[0] + "\n".join(lines[i + 1:j + 1]))
                if isinstance(obj, list):
                    obj = {"input": obj}
                    if stats is not None:
                        stats["array-requests"] = stats.get("array-requests", 0) + 1
                if isinstance(obj, dict) and ("messages" in obj or "input" in obj or "choices" in obj):
                    blocks.append((stamp, obj))
                    if repaired and stats is not None:
                        stats["mask-repaired"] = stats.get("mask-repaired", 0) + 1
                elif obj is None and stats is not None:
                    stats["unparsed"] = stats.get("unparsed", 0) + 1
                i = j
            i += 1
        return blocks

    @staticmethod
    def is_request(block: dict) -> bool:
        return isinstance(block.get("messages") or block.get("input"), list)

    # The CLI's way of ending a session: a tool call whose `summary` is the
    # final answer. The session log records it as a plain assistant message,
    # so it becomes text here too.
    FINAL_TOOL = "task_complete"

    @classmethod
    def parse_wire_requests(cls, blocks: list[tuple[str, dict]]) -> list[Step]:
        """Steps from logged model requests (source 2).

        Blocks are walked in time order. A reply is taken when it arrives (its
        reasoning, text and calls), and each request then adds what is new in
        it: the outputs of those calls, plus anything no logged reply showed.
        Every item is recognised by its keys (`_item_keys`, `_reply_keys`) so
        it is taken once, however many later requests repeat it; that also
        means a request whose history was compacted, or whose old tool outputs
        were cleared, cannot overwrite what was taken first. Taking replies as
        they come keeps a subagent's work after the `task` call that started
        it, as in the session log, rather than before it, which is where the
        parent's next request would first show that call. The prompt (system,
        user, developer items) is not the agent's work and is left out."""
        if not any(cls.is_request(body) for _, body in blocks):
            return []
        steps: list[Step] = []
        names: dict[str, str] = {}
        seen: set = set()
        for _, body in blocks:
            if cls.is_request(body):
                for item in body.get("messages") or body.get("input") or []:
                    if not isinstance(item, dict):
                        continue
                    keys = cls._item_keys(item)
                    if not keys or seen.intersection(keys):
                        continue
                    seen.update(keys)
                    steps.extend(cls._item_steps(item, names))
                continue
            for choice in body.get("choices") or []:
                message = (choice or {}).get("message") or {}
                keys = cls._reply_keys(message)
                if keys and keys <= seen:
                    continue  # the same reply logged twice
                seen.update(keys)
                steps.extend(cls._message_steps(message, names))
        return steps

    @classmethod
    def _item_keys(cls, item: dict) -> set:
        """Identities of one request item, as `_reply_keys` would give them
        for the reply it came from."""
        kind, role = item.get("type"), item.get("role")
        if kind in ("function_call", "custom_tool_call"):
            return {("call", cls._call_id(item))}
        if kind in ("function_call_output", "custom_tool_call_output"):
            return {("output", cls._call_id(item))}
        if kind == "reasoning":
            keys = {("reasoning", v) for v in (item.get("id"), item.get("encrypted_content")) if v}
            return keys or {("reasoning-summary", json.dumps(item.get("summary"), sort_keys=True))}
        if role == "tool":
            return {("output", item.get("tool_call_id"))}
        if role == "assistant":
            keys = {("call", (c or {}).get("id")) for c in item.get("tool_calls") or [] if (c or {}).get("id")}
            text = cls._text_of(item)
            if text:
                keys.add(("text", text))
            return keys or {("assistant", json.dumps(item, sort_keys=True))}
        return set()

    @classmethod
    def _reply_keys(cls, message: dict) -> set:
        """Identities of everything one reply contributed, under the keys the
        requests that repeat it will carry: chat requests repeat the message
        whole, responses requests split it into reasoning, message and call
        items (reasoning recognised by the id or encrypted content that the
        reply's `reasoningBlocks` carry too)."""
        keys = {("call", (c or {}).get("id")) for c in message.get("tool_calls") or [] if (c or {}).get("id")}
        text = cls._text_of(message)
        if text:
            keys.add(("text", text))
        blocks = (message.get("reasoningBlocks") or {}).get("blocks") if isinstance(
            message.get("reasoningBlocks"), dict) else None
        for block in blocks or []:
            if isinstance(block, dict):
                keys.update(("reasoning", v) for v in (block.get("id"), block.get("encrypted_content")) if v)
        if message.get("encrypted_content"):
            keys.add(("reasoning", message["encrypted_content"]))
        return keys

    @staticmethod
    def _text_of(message: dict) -> str:
        """The visible text of an assistant message, in either shape."""
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            return "\n".join(p.get("text", "") for p in content
                             if isinstance(p, dict) and p.get("type") in ("text", "output_text")).strip()
        return ""

    @classmethod
    def wire_turns(cls, blocks: list[tuple[str, dict]]) -> list[tuple[str, list[Step]]]:
        """(timestamp, steps) per logged model reply (source 3)."""
        turns = []
        names: dict[str, str] = {}
        for stamp, body in blocks:
            if "choices" not in body:
                continue
            steps = []
            for choice in body.get("choices") or []:
                steps.extend(cls._message_steps((choice or {}).get("message") or {}, names))
            if steps:
                turns.append((stamp, steps))
        return turns

    @classmethod
    def merge_turns_with_rpc(cls, turns: list[tuple[str, list[Step]]], rpc_text: str | None,
                             gateway: dict | None = None) -> list[Step]:
        """Source 3: the model's calls from its replies, MCP results from rpc.

        An MCP call the model named `<server>-<tool>` (or plain `<tool>`, as
        some versions expose safe outputs) is the gateway's call of `<tool>`
        on `<server>`. Each gateway call (guard calls already dropped)
        claims the model call with that name and equal arguments, else the
        oldest unclaimed one with that name, and its response becomes that
        call's result, placed after the turn. Gateway calls no reply asked for
        (a subagent whose replies were in another log) keep their own
        `copilot-N` id and go with the latest turn before them.

        Each turn ends with a `turn` step. Built-in calls have no result here,
        and a result is what normally closes a round, so without it a reply that
        only used built-in tools would merge with the next one into one step."""
        events = cls.pair_rpc(rpc_text, gateway) if rpc_text else []
        rpc_calls = [call for kind, call in events if kind == "call" and not call["guard"]]
        stamps = [stamp for stamp, _ in turns]
        by_name: dict[str, list[Step]] = {}
        for _, steps in turns:
            for step in steps:
                if step.kind == "action":
                    by_name.setdefault(step.tool, []).append(step)

        results_after: dict[int, list[Step]] = {}
        orphans_after: dict[int, list[Step]] = {}
        for call in rpc_calls:
            candidates = by_name.get(f"{call['server']}-{call['tool']}") or by_name.get(call['tool']) or []
            match = next((s for s in candidates if cls._same_arguments(call["arguments"], s.content)), None)
            if match is None and candidates:
                match = candidates[0]
            turn = max(bisect_right(stamps, call["timestamp"] or "") - 1, 0)
            if match is not None:
                del candidates[next(i for i, s in enumerate(candidates) if s is match)]
                if call["answered"]:
                    results_after.setdefault(turn, []).append(
                        Step("result", cls.name, tool=match.tool, content=call["result"],
                             is_error=call["is_error"], call_id=match.call_id, raw=call["raw_response"]))
            else:
                orphan = [Step("action", cls.name, tool=call["tool"], content=call["arguments"],
                               call_id=call["call_id"], raw=call["raw_request"])]
                if call["answered"]:
                    orphan.append(Step("result", cls.name, tool=call["tool"], content=call["result"],
                                       is_error=call["is_error"], call_id=call["call_id"],
                                       raw=call["raw_response"]))
                orphans_after.setdefault(turn, []).extend(orphan)

        steps: list[Step] = []
        for index, (_, turn_steps) in enumerate(turns):
            steps.extend(turn_steps)
            steps.extend(results_after.get(index, []))
            steps.extend(orphans_after.get(index, []))
            steps.append(Step(TURN_END, cls.name))
        if not turns:
            steps.extend(orphans_after.get(0, []))
        return steps

    @classmethod
    def _item_steps(cls, item: dict, names: dict) -> list[Step]:
        kind, role = item.get("type"), item.get("role")
        if kind == "reasoning":
            summary = [s.get("text") for s in item.get("summary") or []
                       if isinstance(s, dict) and isinstance(s.get("text"), str) and s.get("text").strip()]
            return [Step("thinking", cls.name, content="\n\n".join(summary), raw=item)] if summary else []
        if kind in ("function_call", "custom_tool_call"):
            # A custom (freeform) tool such as apply_patch takes its input as
            # one string, which is also how the session log records it.
            arguments = item.get("input") if kind == "custom_tool_call" else _maybe_json(item.get("arguments"))
            return cls._call_steps(cls._call_id(item), item.get("name"), arguments, names, item)
        if kind in ("function_call_output", "custom_tool_call_output") or role == "tool":
            call_id = cls._call_id(item) if kind else item.get("tool_call_id")
            if names.get(call_id) == cls.FINAL_TOOL:
                return []
            content = item.get("output") if kind else item.get("content")
            return [Step("result", cls.name, tool=names.get(call_id), content=cls._flatten(content),
                         call_id=call_id, raw=item)]
        if role == "assistant":
            return cls._message_steps(item, names)
        return []

    @classmethod
    def _message_steps(cls, message: dict, names: dict) -> list[Step]:
        """One assistant message, chat-completions shaped, as in replies and
        in chat requests: reasoning, then text, then tool calls."""
        steps = []
        for field in ("reasoning_text", "reasoning_content"):
            reasoning = message.get(field)
            if isinstance(reasoning, str) and reasoning.strip():
                steps.append(Step("thinking", cls.name, content=reasoning, raw=message))
                break
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            steps.append(Step("text", cls.name, content=content, raw=message))
        elif isinstance(content, list):
            for part in content:
                if (isinstance(part, dict) and part.get("type") in ("text", "output_text")
                        and isinstance(part.get("text"), str) and part["text"].strip()):
                    steps.append(Step("text", cls.name, content=part["text"], raw=part))
        for call in message.get("tool_calls") or []:
            call = call or {}
            if call.get("type") == "custom":
                custom = call.get("custom") or {}
                name, arguments = custom.get("name"), custom.get("input")
            else:
                function = call.get("function") or {}
                name, arguments = function.get("name"), _maybe_json(function.get("arguments"))
            steps.extend(cls._call_steps(call.get("id"), name, arguments, names, call))
        return steps

    _CUSTOM_PREFIX = "custom_"

    @classmethod
    def _call_id(cls, item: dict) -> str | None:
        """The call id of a responses-shaped call or output item. A custom
        (freeform) tool call is `call_X` there but `custom_call_X` in replies
        and in the session log, which is the form kept."""
        call_id = item.get("call_id") or item.get("id")
        if (item.get("type") or "").startswith("custom_tool_call") and call_id                 and not call_id.startswith(cls._CUSTOM_PREFIX):
            call_id = cls._CUSTOM_PREFIX + call_id
        return call_id

    @classmethod
    def _call_steps(cls, call_id, name, arguments, names: dict, raw) -> list[Step]:
        names[call_id] = name
        if name == cls.FINAL_TOOL:
            summary = arguments.get("summary") if isinstance(arguments, dict) else arguments
            return [Step("text", cls.name, content=summary, raw=raw)] if summary else []
        return [Step("action", cls.name, tool=name, content=arguments, call_id=call_id, raw=raw)]

    @classmethod
    def _same_arguments(cls, logged: Any, sent: Any) -> bool:
        """Equal, except that `[REDACTED]` on either side matches whatever is
        on the other, whether it stands for a whole value or for a secret the
        gateway masked inside a longer string."""
        if logged == REDACTED or sent == REDACTED:
            return True
        if isinstance(logged, str) and isinstance(sent, str) and (REDACTED in logged or REDACTED in sent):
            masked, plain = (logged, sent) if REDACTED in logged else (sent, logged)
            pattern = ".*?".join(re.escape(part) for part in masked.split(REDACTED))
            return re.fullmatch(pattern, plain, re.S) is not None
        if isinstance(logged, dict) and isinstance(sent, dict):
            return logged.keys() == sent.keys() and all(cls._same_arguments(logged[k], sent[k]) for k in logged)
        if isinstance(logged, list) and isinstance(sent, list):
            return len(logged) == len(sent) and all(cls._same_arguments(a, b) for a, b in zip(logged, sent))
        return logged == sent

    # ------------------------------------------------------------------ 4. the gateway transcript

    _AGENT_CALL = re.compile(r"\[client\] MCP tool call request, .*?\btool=(\S+?), args=(.*)$")
    _GUARD = re.compile(r"\[DIFC\] Guard calling backend (\S+) tool (\S+) for metadata")
    _GATEWAY_CALL = re.compile(r"\[rpc\] (\S+?)→tools/call \d+b (\{.*)$")

    @classmethod
    def gateway_calls(cls, gateway_log: str | None) -> dict:
        """What `mcp-gateway.log` says about who made each call, for `pair_rpc`.

        `agent`: (tool, arguments) of every call the agent made, in order.
        Every gateway version seen logs one `[client] MCP tool call request,
        ..., tool=X, args={...}` line per call that came from the agent, and
        nothing like it for the guard's own lookups, so an rpc request that
        matches none of these is the guard's. None when the log has no such
        lines at all.

        `guards`: (server, tool, arguments) of the guard's calls, for a log
        without client lines. Older gateways announce each lookup (`[DIFC]
        Guard calling backend github tool pull_request_read for metadata`)
        right before logging the outgoing request, so the next request to that
        tool on that server is the guard's. Newer ones no longer do, which is
        why `agent` is preferred."""
        agent: list = []
        guards: list = []
        announced: list = []
        for line in (gateway_log or "").splitlines():
            match = cls._AGENT_CALL.search(line)
            if match:
                try:
                    arguments = json.loads(match.group(2))
                except ValueError:
                    arguments = None  # cut short; the tool name alone will have to do
                agent.append((match.group(1), arguments))
                continue
            match = cls._GUARD.search(line)
            if match:
                announced.append((match.group(1), match.group(2)))
                continue
            if not announced:
                continue
            match = cls._GATEWAY_CALL.search(line)
            if not match:
                continue
            try:
                params = json.loads(match.group(2)).get("params") or {}
            except (ValueError, AttributeError):
                continue
            key = (match.group(1), params.get("name"))
            if key in announced:
                announced.remove(key)
                guards.append((key[0], key[1], params.get("arguments")))
        return {"agent": agent or None, "guards": guards}

    @classmethod
    def _is_guard_call(cls, gateway: dict, server: str, tool: str, arguments: Any) -> bool:
        """Whether this rpc request is the guard's, consuming the gateway log
        entry that decided it (`gateway` is `pair_rpc`'s own copy)."""
        agent = gateway.get("agent")
        if agent is not None:
            match = next((c for c in agent if c[0] == tool and cls._same_arguments(arguments, c[1])), None)
            match = match or next((c for c in agent if c[0] == tool and c[1] is None), None)
            if match is None:
                return True
            agent.remove(match)
            return False
        guards = gateway.get("guards") or []
        match = next((g for g in guards if g[0] == server and g[1] == tool
                      and cls._same_arguments(arguments, g[2])), None)
        if match is None:
            return False
        guards.remove(match)
        return True

    _QUOTED = re.compile(r'"([^"]+)"')
    # Short argument values ("2", "get", "asc") occur in far too much text to
    # tell two in-flight calls apart; only distinctive ones are worth scoring.
    _MIN_TOKEN_LEN = 4

    @classmethod
    def parse_rpc_log(cls, text: str, gateway: dict | None = None) -> list[Step]:
        """Flat action/result Steps from one `rpc-messages.jsonl` (source 4),
        leaving out the guard's calls and the responses they claimed."""
        steps: list[Step] = []
        for kind, call in cls.pair_rpc(text, gateway):
            if call["guard"]:
                continue
            if kind == "call":
                steps.append(Step("action", cls.name, tool=call["tool"], content=call["arguments"],
                                  call_id=call["call_id"], raw=call["raw_request"]))
            else:
                steps.append(Step("result", cls.name, tool=call["tool"], content=call["result"],
                                  is_error=call["is_error"], call_id=call["call_id"], raw=call["raw_response"]))
        return steps

    @classmethod
    def pair_rpc(cls, text: str, gateway: dict | None = None) -> list[tuple[str, dict]]:
        """("call" | "response", call) events in transcript order.

        Pairing a response back to the call it answers is the work here. The
        logged requests carry no JSON-RPC id and the gateway rewrites every
        response id to 1, so `call_id` matching is not available; calls also
        run in parallel, so the stream is not alternating and naive next-line
        pairing is wrong. `_claim` stands in for the missing id, per
        `server_id`. Guard calls (by `gateway_calls`) are queued like any
        other, since they take a response that would otherwise be pinned on a
        real call, and come out with `guard` set; only the others are numbered
        `copilot-N`."""
        events: list[tuple[str, dict]] = []
        pending: dict[str, list[dict]] = {}  # server_id -> calls awaiting a response
        gateway = {"agent": list(gateway["agent"]) if gateway and gateway.get("agent") is not None else None,
                   "guards": list((gateway or {}).get("guards") or [])}
        seq = guard_seq = 0

        for event in cls._json_lines(text):
            server = event.get("server_id") or "unknown"
            payload = event.get("payload")
            payload = payload if isinstance(payload, dict) else {}
            kind = cls._message_kind(event)

            if kind == "request":
                if (event.get("method") or payload.get("method")) != "tools/call":
                    continue  # tools/list and friends are session setup, not agent actions
                params = payload.get("params") or {}
                tool, arguments = params.get("name"), params.get("arguments")
                guard = cls._is_guard_call(gateway, server, tool, arguments)
                if guard:
                    guard_seq += 1
                    call_id = f"guard-{guard_seq}"
                else:
                    seq += 1
                    call_id = f"copilot-{seq}"
                call = {"call_id": call_id, "server": server, "tool": tool, "arguments": arguments,
                        "timestamp": event.get("timestamp"), "guard": guard, "answered": False,
                        "result": None, "is_error": False, "raw_request": event, "raw_response": None}
                pending.setdefault(server, []).append(call)
                events.append(("call", call))

            elif kind == "response":
                result = payload.get("result")
                if isinstance(result, dict) and "tools" in result:
                    continue  # answer to a tools/list, which was never queued
                queue = pending.get(server)
                if not queue:
                    continue  # nothing in flight on this server to attribute it to
                content, is_error = cls._response_body(event, payload, result)
                call = cls._claim(queue, event.get("error"), content)
                call.update(answered=True, result=content, is_error=is_error, raw_response=event)
                events.append(("response", call))

        return events

    @staticmethod
    def _json_lines(text: str) -> Iterator[dict]:
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                yield event

    @staticmethod
    def _message_kind(event: dict) -> str | None:
        """'request', 'response', or None for anything that is neither.

        The gateway has written two line formats, depending on its version:
        `"event": "rpc_request" | "rpc_response"` (`_schema: rpc-message/v2`),
        and `"type": "REQUEST" | "RESPONSE"` with no `event` at all. Every
        other field is shared. Other `type`s, such as `DIFC_FILTERED`, are the
        gateway's own notes about content it withheld, not traffic to pair up.
        """
        tag, kind = event.get("event"), event.get("type")
        if tag == "rpc_request" or kind == "REQUEST":
            return "request"
        if tag == "rpc_response" or kind == "RESPONSE":
            return "response"
        return None

    @classmethod
    def _response_body(cls, event: dict, payload: dict, result: Any) -> tuple[Any, bool]:
        error = event.get("error")
        if error:
            return error, True
        if isinstance(result, dict):
            return cls._flatten(result.get("content")), bool(result.get("isError"))
        # The gateway could not parse the response but did not label it either.
        return payload.get("_raw", payload), True

    @staticmethod
    def _flatten(blocks: Any) -> Any:
        """Collapse content blocks to the text the model actually saw,
        keeping anything that is not text (images, resources) as JSON."""
        if not isinstance(blocks, list):
            return blocks
        parts = []
        for block in blocks:
            if isinstance(block, dict) and block.get("type") in ("text", "input_text", "output_text"):
                parts.append(block.get("text", ""))
            else:
                parts.append(json.dumps(block, ensure_ascii=False))
        return "\n".join(parts)

    @classmethod
    def _claim(cls, queue: list[dict], error: Any, content: Any) -> dict:
        """Pop the in-flight call this response most plausibly answers.

        * a rejected call is named in the response's `error` string, so the
          oldest in-flight call whose tool name the error quotes claims it;
        * a successful response usually echoes its own arguments back (an issue
          number, a repo name), so the in-flight call with the most argument
          values present in the response body claims it.

        Ties and responses with no signal at all fall back to the oldest
        in-flight call, which is exact whenever nothing was actually running
        concurrently."""
        if error:
            quoted = set(cls._QUOTED.findall(error)) if isinstance(error, str) else set()
            for index, call in enumerate(queue):
                if call["tool"] in quoted:
                    return queue.pop(index)
            return queue.pop(0)

        if isinstance(content, str) and len(queue) > 1:
            best, best_score = 0, 0
            for index, call in enumerate(queue):
                score = sum(1 for token in cls._tokens(call["arguments"]) if token in content)
                if score > best_score:  # strict, so an all-zero scan stays FIFO
                    best, best_score = index, score
            return queue.pop(best)

        return queue.pop(0)

    @classmethod
    def _tokens(cls, value: Any) -> Iterator[str]:
        """Every distinctive scalar in a call's arguments, however nested."""
        if isinstance(value, dict):
            for nested in value.values():
                yield from cls._tokens(nested)
        elif isinstance(value, (list, tuple)):
            for nested in value:
                yield from cls._tokens(nested)
        elif isinstance(value, bool) or value is None:
            return
        elif isinstance(value, (str, int, float)):
            token = str(value)
            if len(token) >= cls._MIN_TOKEN_LEN:
                yield token
