import json
from src.models.base import BaseLLMClient

JUDGE_PROMPT = """
Evalúa la siguiente respuesta de un modelo de IA.

Pregunta: {prompt}
Respuesta esperada (referencia): {expected}
Respuesta del modelo: {response}

Devuelve ÚNICAMENTE un JSON con este formato, sin texto adicional:
{{
  "score": <número entre 0 y 10>,
  "accuracy": <número entre 0 y 10>,
  "clarity": <número entre 0 y 10>,
  "completeness": <número entre 0 y 10>,
  "reasoning": "<explicación breve en español>"
}}
"""

class LLMJudge:
    def __init__(self, judge_client: BaseLLMClient):
        self.judge = judge_client

    async def evaluate(
        self, prompt: str, response: str, expected: str = ""
    ) -> dict:
        judge_prompt = JUDGE_PROMPT.format(
            prompt=prompt,
            expected=expected or "No hay respuesta de referencia",
            response=response,
        )
        result = await self.judge.complete(judge_prompt)

        try:
            clean = result.content.strip()
            if "```" in clean:
                clean = clean.split("```")[1]
                if clean.startswith("json"):
                    clean = clean[4:]
            return json.loads(clean)
        except json.JSONDecodeError:
            return {
                "score": 0,
                "accuracy": 0,
                "clarity": 0,
                "completeness": 0,
                "reasoning": "Error al parsear respuesta del juez",
                "raw": result.content,
            }