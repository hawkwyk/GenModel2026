import json
from pathlib import Path
from typing import Any

from .instrumentation import read_jsonl, write_json


def select_records(run_dir: str | Path, config_id: str | None = None) -> tuple[Path, str, list[dict[str, Any]]]:
    run_dir = Path(run_dir)
    metrics = [row for row in read_jsonl(run_dir / "metrics.jsonl") if row.get("status") == "ok"]
    config_ids = sorted({row["config_id"] for row in metrics})
    if not config_ids:
        raise ValueError(f"No completed generations in {run_dir}")
    if config_id is None:
        if len(config_ids) != 1:
            raise ValueError(f"Specify --config-id; available values: {config_ids}")
        config_id = config_ids[0]
    records = [
        row for row in metrics
        if row["config_id"] == config_id and row.get("repetition", 0) == 0
    ]
    if not records:
        raise ValueError(f"No records for {config_id}")
    return run_dir, config_id, records


def quality_paths(run_dir: Path, config_id: str, metric: str, reference: str | None = None):
    directory = run_dir / "quality" / config_id
    suffix = f"__{reference}" if reference else ""
    return directory / f"{metric}{suffix}.json", directory / f"{metric}_scores{suffix}.jsonl"


def save_summary(path: Path, summary: dict[str, Any], scores: list[dict[str, Any]], scores_path: Path) -> None:
    write_json(summary, path)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    with scores_path.open("w", encoding="utf-8") as handle:
        for score in scores:
            handle.write(json.dumps(score, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
