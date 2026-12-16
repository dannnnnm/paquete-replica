from trajectory import Step, _maybe_json


class Adapter:
    name = "generic"

    @staticmethod
    def sniff(event: dict) -> bool:
        raise NotImplementedError

    @staticmethod
    def parse(event: dict) -> list[Step]:
        raise NotImplementedError


class ClaudeAdapter(Adapter):
    """Anthropic Messages API / Claude Code stream-json events.

    Shape: {"type": "system"|"assistant"|"user"|"result", ...}, with the
    actual role nested one level down in "message" for assistant/user turns.
    Distinguishing feature vs. the other providers: no top-level "role" key.
    """

    name = "claude"
    _TYPES = {"system", "assistant", "user", "result"}

    @staticmethod
    def sniff(event: dict) -> bool:
        return event.get("type") in ClaudeAdapter._TYPES and "role" not in event

    @staticmethod
    def parse(event: dict) -> list[Step]:
        steps: list[Step] = []
        t = event.get("type")

        if t == "system":
            steps.append(Step("system", "claude", content=event, raw=event))

        elif t == "assistant":
            for block in event.get("message", {}).get("content", []):
                bt = block.get("type")
                if bt == "thinking":
                    steps.append(Step("thinking", "claude", content=block.get("thinking", ""), raw=block))
                elif bt == "text":
                    steps.append(Step("text", "claude", content=block.get("text", ""), raw=block))
                elif bt == "tool_use":
                    steps.append(Step("action", "claude", tool=block.get("name"), content=block.get("input"),
                                       call_id=block.get("id"), raw=block))

        elif t == "user":
            for block in event.get("message", {}).get("content", []):
                if block.get("type") == "tool_result":
                    steps.append(Step("result", "claude", content=block.get("content"),
                                       is_error=bool(block.get("is_error")),
                                       call_id=block.get("tool_use_id"), raw=block))

        elif t == "result":
            steps.append(Step("final", "claude", content=event, raw=event))

        return steps


class GoogleAdapter(Adapter):
    """Gemini generateContent request/response turns.

    Shape: either a response with "candidates": [{"content": {"parts": [...]}}],
    or a single conversation turn {"role": "user"/"model", "parts": [...]}.
    Parts carry "text" (optionally with "thought": true for thinking), or
    "functionCall" / "functionResponse" for actions and results.
    """

    name = "google"

    @staticmethod
    def sniff(event: dict) -> bool:
        return "parts" in event or "candidates" in event

    @staticmethod
    def parse(event: dict) -> list[Step]:
        if "candidates" in event:
            steps: list[Step] = []
            for cand in event["candidates"]:
                steps.extend(GoogleAdapter._parts(cand.get("content", {}).get("parts", [])))
            return steps
        return GoogleAdapter._parts(event.get("parts", []))

    @staticmethod
    def _parts(parts: list) -> list[Step]:
        steps: list[Step] = []
        for part in parts:
            if not isinstance(part, dict):
                continue
            if "functionCall" in part:
                fc = part["functionCall"]
                steps.append(Step("action", "google", tool=fc.get("name"), content=fc.get("args"), raw=part))
            elif "functionResponse" in part:
                fr = part["functionResponse"]
                steps.append(Step("result", "google", tool=fr.get("name"), content=fr.get("response"), raw=part))
            elif part.get("thought"):
                steps.append(Step("thinking", "google", content=part.get("text", ""), raw=part))
            elif "text" in part:
                steps.append(Step("text", "google", content=part.get("text", ""), raw=part))
        return steps


class OpenAIAdapter(Adapter):
    """OpenAI Chat Completions messages, or Responses API items.

    Chat Completions: {"role": "system"|"user"|"assistant"|"tool", ...},
    assistant turns carry "tool_calls": [{"function": {"name","arguments"}}]
    (arguments is a JSON *string*); results come back as role="tool" messages
    with "tool_call_id".

    Responses API: flat items with "type" in
    {"message", "function_call", "function_call_output", "reasoning"}
    (reasoning only ever exposes a summary, never the raw chain of thought).
    """

    name = "openai"
    _ROLES = {"system", "user", "assistant", "tool", "developer"}

    @staticmethod
    def sniff(event: dict) -> bool:
        if "parts" in event or "candidates" in event:
            return False  # Gemini-shaped, not OpenAI
        if event.get("role") in OpenAIAdapter._ROLES:
            return True
        return event.get("type") in {"function_call", "function_call_output", "reasoning"}

    @staticmethod
    def parse(event: dict) -> list[Step]:
        steps: list[Step] = []
        role = event.get("role")
        etype = event.get("type")

        if etype == "reasoning":
            summary = event.get("summary") or []
            text = " ".join(s.get("text", "") for s in summary if isinstance(s, dict))
            steps.append(Step("thinking", "openai", content=text, raw=event))
            return steps

        if etype == "function_call":
            steps.append(Step("action", "openai", tool=event.get("name"),
                               content=_maybe_json(event.get("arguments")),
                               call_id=event.get("call_id") or event.get("id"), raw=event))
            return steps

        if etype == "function_call_output":
            steps.append(Step("result", "openai", content=event.get("output"),
                               call_id=event.get("call_id"), raw=event))
            return steps

        if role == "assistant":
            content = event.get("content")
            if isinstance(content, str) and content:
                steps.append(Step("text", "openai", content=content, raw=event))
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") in {"text", "output_text"}:
                        steps.append(Step("text", "openai", content=part.get("text", ""), raw=part))
            for call in event.get("tool_calls") or []:
                fn = call.get("function", {})
                steps.append(Step("action", "openai", tool=fn.get("name"),
                                   content=_maybe_json(fn.get("arguments")),
                                   call_id=call.get("id"), raw=call))
        elif role == "tool":
            steps.append(Step("result", "openai", content=event.get("content"),
                               call_id=event.get("tool_call_id"), raw=event))
        elif role in {"system", "developer"}:
            steps.append(Step("system", "openai", content=event.get("content"), raw=event))
        elif role == "user":
            steps.append(Step("text", "openai", content=event.get("content"), raw=event))

        return steps


# Copilot is not a line sniffer; it lives in its own module and is re-exported
# here so the adapters can still be imported from one place.
from copilot_adapter import CopilotAdapter  # noqa: E402,F401
