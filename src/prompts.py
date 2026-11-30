import json
from pathlib import Path
from typing import Any, Iterable


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not record.get("prompt") or not record.get("prompt_id"):
                raise ValueError(f"Invalid prompt record at {path}:{line_number}")
            records.append(record)
    return records


def iter_jobs(
    prompts: Iterable[dict[str, Any]], seeds: list[int] | None = None
):
    for record in prompts:
        for seed in seeds if seeds is not None else record.get("seeds", [0]):
            yield record, int(seed)
