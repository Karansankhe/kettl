import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from kettl.cli import app
from kettl.config import load_config
from kettl.config.schemas import TrainConfig
from kettl.trainers.data import load_training_dataset

ROOT = Path(__file__).resolve().parents[1]
CATALOG = sorted((ROOT / "configs/recipes").glob("*/*.yaml"))


@pytest.mark.parametrize("recipe", CATALOG, ids=lambda path: str(path.relative_to(ROOT)))
def test_catalog_recipe_dry_run(recipe):
    result = CliRunner().invoke(app, ["train", "-c", str(recipe), "--dry-run"])
    assert result.exit_code == 0, result.output


def test_catalog_outputs_are_distinct():
    recipes = [load_config(path) for path in CATALOG]
    assert recipes
    assert len({recipe.output_dir for recipe in recipes}) == len(recipes)


def test_load_selected_hub_subset_and_split(monkeypatch):
    dataset = [{"text": "example"}]
    load = Mock(return_value=dataset)
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load))
    config = TrainConfig(
        task="train", model="org/model", dataset="org/dataset", dataset_subset="raw",
        dataset_split="train[:1]", dataset_revision="a" * 40, max_records=1,
    )
    assert load_training_dataset(config) is dataset
    load.assert_called_once_with("org/dataset", name="raw", split="train[:1]", revision="a" * 40)


@pytest.mark.parametrize("selector", [{"dataset_subset": "raw"}, {"dataset_split": "test"}])
def test_hub_selectors_are_rejected_for_local_inputs(selector):
    with pytest.raises(ValueError, match="select Hub data"):
        TrainConfig(task="train", model="org/model", dataset="local.jsonl", **selector)
