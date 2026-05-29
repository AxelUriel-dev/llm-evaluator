from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

@dataclass
class LLMResponse:
    model_id: str
    content: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    error: Optional[str] = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class BaseLLMClient(ABC):
    model_id: str
    input_price_per_1m: float
    output_price_per_1m: float

    def calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * self.input_price_per_1m / 1_000_000
            + output_tokens * self.output_price_per_1m / 1_000_000
        )

    @abstractmethod
    async def complete(self, prompt: str, system: str = "") -> LLMResponse:
        pass