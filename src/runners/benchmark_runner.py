import asyncio
from dataclasses import dataclass, field
from typing import List
from src.models.base import BaseLLMClient, LLMResponse

@dataclass
class BenchmarkCase:
    id: str
    prompt: str
    expected: str = ""
    category: str = "general"
    system_prompt: str = ""

@dataclass
class BenchmarkResult:
    case: BenchmarkCase
    responses: dict = field(default_factory=dict)

class BenchmarkRunner:
    def __init__(self, clients: List[BaseLLMClient]):
        self.clients = clients

    async def run_case(self, case: BenchmarkCase) -> BenchmarkResult:
        tasks = {
            client.model_id: client.complete(case.prompt, case.system_prompt)
            for client in self.clients
        }
        responses = {}
        results = await asyncio.gather(*tasks.values(), return_exceptions=True)

        for model_id, result in zip(tasks.keys(), results):
            if isinstance(result, Exception):
                responses[model_id] = str(result)
            else:
                responses[model_id] = result

        return BenchmarkResult(case=case, responses=responses)

    async def run_dataset(
        self, cases: List[BenchmarkCase], concurrency: int = 5
    ) -> List[BenchmarkResult]:
        semaphore = asyncio.Semaphore(concurrency)

        async def run_with_limit(case):
            async with semaphore:
                return await self.run_case(case)

        return await asyncio.gather(*[run_with_limit(c) for c in cases])