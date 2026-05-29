import anthropic
import time
from .base import BaseLLMClient, LLMResponse

class ClaudeClient(BaseLLMClient):
    model_id = "claude-sonnet-4-20250514"
    input_price_per_1m = 3.00
    output_price_per_1m = 15.00

    def __init__(self, api_key: str):
        self.client = anthropic.AsyncAnthropic(api_key=api_key)

    async def complete(self, prompt: str, system: str = "") -> LLMResponse:
        start = time.monotonic()
        try:
            resp = await self.client.messages.create(
                model=self.model_id,
                max_tokens=1024,
                system=system or "You are a helpful assistant.",
                messages=[
                    {"role": "user", "content": prompt}
                ],
            )
            latency = (time.monotonic() - start) * 1000

            input_tokens = resp.usage.input_tokens
            output_tokens = resp.usage.output_tokens

            return LLMResponse(
                model_id=self.model_id,
                content=resp.content[0].text,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency,
                cost_usd=self.calculate_cost(input_tokens, output_tokens),
            )
        except Exception as e:
            return LLMResponse(
                model_id=self.model_id, content="", input_tokens=0,
                output_tokens=0, latency_ms=0, cost_usd=0, error=str(e),
            )