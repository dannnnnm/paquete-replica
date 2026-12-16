import json

from dataclasses import dataclass, asdict, field
from typing import Any


@dataclass
class Step:
    kind: str            # thinking | text | action | result | system | final | turn | unknown
    provider: str        # claude | openai | google | unknown
    tool: str | None = None
    content: Any = None
    is_error: bool = False
    call_id: str | None = None
    raw: Any = field(default=None, repr=False)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("raw", None)
        return d


# A step that carries nothing but closes the open round: emitted where a source knows the model's
# reply ended but no result marks it (see CopilotAdapter.merge_turns_with_rpc).
TURN_END = "turn"

def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value