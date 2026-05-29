from google import genai
from google.genai import types
import time
from .base import BaseLLMClient, LLMResponse

class GeminiClient(BaseLLMClient):
    model_id = "gemini-2.0-flash"
    input_price_per_1m = 0.10
    output_price_per_1m = 0.40

    def __init__(self, api_key: str):
        self.client = genai.Client(api_key=api_key)

    async def complete(self, prompt: str, system: str = "") -> LLMResponse:
        start = time.monotonic()
        try:
            config = types.GenerateContentConfig(
                system_instruction=system if system else None,
            )
            # Llamada sincrónica (compatible con Streamlit)
            response = self.client.models.generate_content(
                model=self.model_id,
                contents=prompt,
                config=config,
            )
            latency = (time.monotonic() - start) * 1000
            input_tokens = response.usage_metadata.prompt_token_count
            output_tokens = response.usage_metadata.candidates_token_count

            return LLMResponse(
                model_id=self.model_id,
                content=response.text,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency,
                cost_usd=self.calculate_cost(input_tokens, output_tokens),
            )
        except Exception as e:
            print(f"ERROR GEMINI: {e}")
            return LLMResponse(
                model_id=self.model_id, content="", input_tokens=0,
                output_tokens=0, latency_ms=0, cost_usd=0, error=str(e),
            )
            