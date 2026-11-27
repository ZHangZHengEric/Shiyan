import json
import tempfile
import unittest
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from shiyan.data import build_dataset


class PretrainPackingTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "train.jsonl"
        backend = Tokenizer(models.WordLevel(
            {piece: index for index, piece in enumerate(("[UNK]", "<bos>", "<eos>", "a", "b", "c", "d"))},
            unk_token="[UNK]",
        ))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, bos_token="<bos>", eos_token="<eos>")

    def write_documents(self, texts):
        self.path.write_text("".join(json.dumps({"text": text}) + "\n" for text in texts), encoding="utf-8")

    def test_packs_documents_and_masks_boundaries(self):
        self.write_documents(["a b", "c", "d a b"])
        dataset = build_dataset(str(self.path), "pretrain", self.tokenizer, 5)
        self.assertEqual(list(dataset), [
            {"input_ids": [1, 3, 4, 2, 1], "attention_mask": [1] * 5, "labels": [-100, 3, 4, 2, -100]},
            {"input_ids": [5, 2, 1, 6, 3], "attention_mask": [1] * 5, "labels": [-100, 2, -100, 6, 3]},
        ])

    def test_packs_across_tokenizer_batches(self):
        self.write_documents(["a"] * 128 + ["b"])
        dataset = build_dataset(str(self.path), "pretrain", self.tokenizer, 7)
        ids = [token for row in dataset for token in row["input_ids"]]
        self.assertEqual(ids, ([1, 3, 2] * 128 + [1, 4, 2])[:55 * 7])

    def test_small_input_and_cache_invalidation(self):
        self.write_documents(["a"])
        first = build_dataset(str(self.path), "pretrain", self.tokenizer, 8)
        cached = build_dataset(str(self.path), "pretrain", self.tokenizer, 8)
        self.assertEqual(first.cache_files, cached.cache_files)
        self.assertEqual(first[0]["input_ids"], [1, 3, 2])
        self.write_documents(["b"])
        updated = build_dataset(str(self.path), "pretrain", self.tokenizer, 8)
        self.assertEqual(updated[0]["input_ids"], [1, 4, 2])
