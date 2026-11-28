import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerFast, default_data_collator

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

    def test_reuses_token_stream_at_different_lengths(self):
        self.write_documents(["a " * 65_535, "b " * 8192])
        datasets = {
            length: build_dataset(str(self.path), "pretrain", self.tokenizer, length)
            for length in (2048, 4096, 8192, 2049)
        }
        self.assertTrue(all(data.cache_files == datasets[2048].cache_files for data in datasets.values()))
        self.assertEqual(len(datasets[8192]), 9)
        self.assertEqual(datasets[8192][8]["input_ids"][:4], [2, 1, 4, 4])
        self.assertEqual(datasets[8192][8]["labels"][:4], [-100, -100, 4, 4])

        # This view crosses an Arrow storage chunk and contains a document boundary.
        sample = datasets[2049][31]
        self.assertEqual(sample["input_ids"][2016:2020], [3, 2, 1, 4])
        self.assertEqual(sample["labels"][2016:2020], [3, 2, -100, 4])

    def test_reads_prepared_binary_stream_at_different_lengths(self):
        tokenizer_path = self.path.parent / "tokenizer"
        self.tokenizer.save_pretrained(tokenizer_path)
        tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_path)
        cache = self.path.parent / "prepared"
        cache.mkdir()
        np.array([1, 3, 4, 2, 1, 5, 2, 1, 6, 3, 4, 2], dtype="<u2").tofile(cache / "tokens.bin")
        np.array([0, 4, 7], dtype="<u8").tofile(cache / "starts.bin")
        (cache / "manifest.json").write_text(json.dumps({
            "positions": 12,
            "documents": 3,
            "tokenizer_sha256": sha256((tokenizer_path / "tokenizer.json").read_bytes()).hexdigest(),
        }))
        for length in (5, 8, 16):
            self.write_documents(["a b", "c", "d a b"])
            packed = build_dataset(str(cache), "pretrain", tokenizer, length)
            original = build_dataset(str(self.path), "pretrain", tokenizer, length)
            self.assertEqual(list(packed), list(original))
            batch = next(iter(DataLoader(packed, batch_size=2, collate_fn=default_data_collator)))
            expected = default_data_collator(list(original))
            for key, value in expected.items():
                self.assertEqual(batch[key].dtype, value.dtype)
                self.assertEqual(batch[key].tolist(), value.tolist())

    def test_packs_across_binary_files_like_a_single_stream(self):
        tokenizer_dir = self.path.parent / "tokenizer"
        self.tokenizer.save_pretrained(tokenizer_dir)
        tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir)
        checksum = sha256((tokenizer_dir / "tokenizer.json").read_bytes()).hexdigest()
        root = self.path.parent / "segmented"
        for name, ids in (("old", [1, 3, 2]), ("new", [1, 4, 5, 6, 2])):
            part = root / name
            part.mkdir(parents=True)
            np.array(ids, dtype="<u2").tofile(part / "tokens.bin")
            np.array([0], dtype="<u8").tofile(part / "starts.bin")
            (part / "manifest.json").write_text(json.dumps({
                "positions": len(ids), "documents": 1, "tokenizer_sha256": checksum,
            }))
        (root / "manifest.json").write_text(json.dumps({
            "segments": ["old", "new"], "positions": 8, "documents": 2, "tokenizer_sha256": checksum,
        }))
        self.write_documents(["a", "b c d"])
        for length in (2, 3, 4, 8, 16):
            packed = build_dataset(str(root), "pretrain", tokenizer, length)
            baseline = build_dataset(str(self.path), "pretrain", tokenizer, length)
            self.assertEqual(list(packed), list(baseline))
