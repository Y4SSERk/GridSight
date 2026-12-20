"""A folder to upload as a private Kaggle Dataset: data, trainer, config and a ready notebook.

    uv run gridsight kaggle-bundle --data data/finetuning/rerank_v1 --out data/finetuning/kaggle

Only training runs on Kaggle: the dataset is built here (it needs the live retrieval), and the
adapter comes back here for GridSight's promotion gate (`gridsight import-reranker-adapter`).
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

from gridsight.experiment import lora_trainer
from gridsight.experiment.lora_trainer import TrainConfig, load_groups

NOTEBOOK = "gridsight_reranker_lora.ipynb"
ZIP_NAME = "gridsight_reranker_lora"


def _cell(kind: str, source: str) -> dict[str, Any]:
    cell: dict[str, Any] = {"cell_type": kind, "metadata": {}, "source": source.strip("\n")}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell


def notebook(peft_version: str) -> dict[str, Any]:
    """The Kaggle notebook: GPU check, pilot run, full run, zipped adapter."""
    run = (
        '!python "{BUNDLE}/lora_trainer.py" --data "{BUNDLE}/dataset.jsonl" '
        '--config "{BUNDLE}/train_config.json"'
    )
    cells = [
        _cell(
            "markdown",
            """
# GridSight reranker: LoRA training on a Kaggle GPU

1. **Settings → Accelerator: GPU T4 x2** (one GPU is used) and **Internet: on** (the base model
   is downloaded from Hugging Face; both need a verified phone number).
2. **Add Input** → this bundle (uploaded as a private Dataset).
3. **Save Version → Save & Run All**: the run continues after you close the tab.
4. Download `gridsight_reranker_lora.zip` from the version's **Output** into GridSight's
   `data/finetuning/`, then run the promotion gate (README, "Fine-tuning the reranker"):

   ```
   docker compose -f docker/docker-compose.yml --env-file .env --profile finetune \\
     run --rm reranker-import
   ```
""",
        ),
        _cell(
            "code",
            """
import glob
import json
import shutil
from pathlib import Path

import torch

assert torch.cuda.is_available(), "No GPU: Settings > Accelerator > GPU T4 x2"
print(torch.cuda.get_device_name(0))
BUNDLE = Path(glob.glob("/kaggle/input/**/train_config.json", recursive=True)[0]).parent
print("bundle:", BUNDLE)
print(json.loads((BUNDLE / "train_config.json").read_text()))
""",
        ),
        _cell("code", f'!pip install -q "peft=={peft_version}"'),
        _cell(
            "markdown",
            "## Pilot: 100 groups, 1 epoch (measures the speed, prints the projected full run)",
        ),
        _cell("code", run + " --out /kaggle/working/pilot --limit-groups 100 --epochs 1"),
        _cell("markdown", "## Full run (best epoch kept, early stop on validation nDCG@5)"),
        _cell("code", run + " --out /kaggle/working/run"),
        _cell(
            "code",
            f"""
report = json.loads(Path("/kaggle/working/run/train_report.json").read_text())
print(json.dumps({{k: report[k] for k in ("baseline_val", "history", "best_epoch",
                  "adapter_saved", "training_seconds")}}, indent=2))
shutil.make_archive("/kaggle/working/{ZIP_NAME}", "zip", "/kaggle/working/run")
print("download /kaggle/working/{ZIP_NAME}.zip from this version's Output")
""",
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_bundle(data_dir: Path, out_dir: Path, cfg: TrainConfig) -> dict[str, Any]:
    """Write the bundle folder; returns a summary."""
    data_file = data_dir / "dataset.jsonl"
    if not data_file.is_file():
        raise FileNotFoundError(f"{data_file} not found: run `gridsight build-rerank-dataset`")
    splits = load_groups(data_file)
    if not splits["train"] or not splits["val"]:
        raise ValueError("The dataset needs train and val groups to be trained on Kaggle")
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(data_file, out_dir / "dataset.jsonl")
    card = data_dir / "dataset_card.json"
    if card.is_file():
        shutil.copyfile(card, out_dir / "dataset_card.json")
    shutil.copyfile(Path(lora_trainer.__file__), out_dir / "lora_trainer.py")
    (out_dir / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    (out_dir / NOTEBOOK).write_text(
        json.dumps(notebook(version("peft")), indent=1), encoding="utf-8"
    )
    return {
        "bundle": str(out_dir),
        "groups": {k: len(v) for k, v in splits.items()},
        "base_model": cfg.base_model,
        "revision": cfg.revision,
        "files": sorted(p.name for p in out_dir.iterdir()),
    }
