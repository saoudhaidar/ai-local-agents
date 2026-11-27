from dataclasses import dataclass, field
from typing import Any

@dataclass(frozen=True)
class Message:
    role: str
    content: str

    def __post_init__(self):
        if self.role not in {"system", "user", "assistant", "tool"}:
            raise ValueError(f"Unsupported message role: {self.role}")
        if not isinstance(self.content, str):
            raise TypeError("Message content must be a string")

@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]

@dataclass(frozen=True)
class GenerationRequest:
    model: str
    messages: list[Message]
    temperature: float = 0.2
    max_tokens: int = 1024
    timeout_seconds: float | None = None
    json_schema: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None

    def __post_init__(self):
        if not self.model.strip() or not self.messages:
            raise ValueError("Model alias and at least one message are required")
        if not 0 <= self.temperature <= 2 or self.max_tokens < 1:
            raise ValueError("Invalid generation parameters")

@dataclass
class GenerationResponse:
    content: str
    model: str
    provider: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class EmbeddingResponse:
    vectors: list[list[float]]
    model: str
    provider: str
