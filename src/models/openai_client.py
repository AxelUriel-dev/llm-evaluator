from openai import AsyncOpenAI
import time
from .base import BaseLLMClient, LLMResponse

class OpenAIClient(BaseLLMClient):
    model_id = "gpt-4o"
    input_price_per_1m = 2.50
    output_price_per_1m = 10.00

    def __init__(self, api_key: str):
        self.client = AsyncOpenAI(api_key=api_key)

    async def complete(self, prompt: str, system: str = "") -> LLMResponse:
        start = time.monotonic()
        try:
            resp = await self.client.chat.completions.create(
                model=self.model_id,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            )
            latency = (time.monotonic() - start) * 1000
            usage = resp.usage
            return LLMResponse(
                model_id=self.model_id,
                content=resp.choices[0].message.content,
                input_tokens=usage.prompt_tokens,
                output_tokens=usage.completion_tokens,
                latency_ms=latency,
                cost_usd=self.calculate_cost(
                    usage.prompt_tokens, usage.completion_tokens
                ),
            )
        except Exception as e:
            return LLMResponse(
                model_id=self.model_id, content="", input_tokens=0,
                output_tokens=0, latency_ms=0, cost_usd=0, error=str(e),
            )