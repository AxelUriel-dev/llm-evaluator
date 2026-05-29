import json
import os
from dataclasses import dataclass

@dataclass
class DatasetCase:
    id: str
    prompt: str
    expected: str
    category: str

def load_dataset(filepath: str) -> list[DatasetCase]:
    cases = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data = json.loads(line)
                cases.append(DatasetCase(
                    id=data.get("id", ""),
                    prompt=data.get("prompt", ""),
                    expected=data.get("expected", ""),
                    category=data.get("category", "general"),
                ))
    return cases

def get_available_datasets() -> list[str]:
    datasets_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "datasets"
    )
    return [f for f in os.listdir(datasets_path) if f.endswith(".jsonl")]