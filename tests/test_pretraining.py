from unittest.mock import Mock

import pytest

from kettl.config.schemas import TrainConfig
from kettl.trainers.pretraining import raw_text_dataset


@pytest.mark.parametrize("options, message", [
    ({"method": "pretrain"}, "pretraining block"),
    ({"method": "sft", "pretraining": {}}, "pretraining block"),
    ({"method": "pretrain", "pretraining": {"source": "scratch"}, "adapter": "lora"}, "adapter: none"),
    ({"method": "pretrain", "pretraining": {"sequence_length": 1}}, "greater than or equal to 2"),
])
def test_pretraining_validation(options, message):
    with pytest.raises(ValueError, match=message):
        TrainConfig(task="train", model="template", dataset="corpus.jsonl", **options)


def test_pretraining_excludes_other_columns_and_rejects_blank_text():
    dataset = Mock(column_names=["text", "prompt", "completion"])
    dataset.__len__ = Mock(return_value=1)
    text_only = dataset.select_columns.return_value
    text_only.iter.return_value = [{"text": ["raw document"]}]
    assert raw_text_dataset(dataset) is text_only
    dataset.select_columns.assert_called_once_with(["text"])
    text_only.iter.return_value = [{"text": [" "]}]
    with pytest.raises(ValueError, match="nonempty strings"):
        raw_text_dataset(dataset)
