import argparse
import hashlib
import json
import re
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from transformers import AutoTokenizer

from shiyan.data import build_dataset
if __package__:
    from .prepare_pretrain import EMAIL
else:
    from prepare_pretrain import EMAIL

parser = argparse.ArgumentParser()
parser.add_argument("--data-root", type=Path, required=True)
root = parser.parse_args().data_root.resolve()
work = root / "manifests/mdn-v1"
archive = root / "raw/mdn/learning-area.tar.gz"
target = root / "prepared/mdn-code-v1"
tokenizer_path = root / "prepared/tokenizer-v1"
tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
version = dict(row.split("\t") for row in (work / "versions.tsv").read_text().splitlines())["learning-area"]
skipped = {"node_modules", "vendor", "dist", "build", "third-party", "third_party"}
seen = set()
stats = {split: dict(documents=0, body_tokens=0) for split in ("train", "validation")}
with TemporaryDirectory(prefix=".mdn-code-", dir=target.parent) as temporary:
    staged = Path(temporary) / "dataset"
    staged.mkdir()
    with tarfile.open(archive, "r:gz") as tar, (staged / "train.jsonl").open("w", encoding="utf-8") as train, (
        staged / "validation.jsonl"
    ).open("w", encoding="utf-8") as val:
        outputs = {"train":train, "validation":val}
        for member in tar:
            name = Path(member.name)
            if not member.isfile() or name.suffix not in (".js", ".py") or not 96 <= member.size <= 16000:
                continue
            if skipped.intersection(name.parts) or name.name.endswith(".min.js"):
                continue
            handle = tar.extractfile(member)
            if handle is None:
                continue
            try:
                text = handle.read().decode("utf-8")
            except UnicodeError:
                continue
            if "\x00" in text or re.search(r"(?im)@license|SPDX-License-Identifier|sourceMappingURL", text):
                continue
            text = EMAIL.sub("[email]", text)
            digest = hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()
            if digest in seen:
                continue
            ids = tokenizer(text, add_special_tokens=False, split_special_tokens=True, verbose=False)["input_ids"]
            if not 40 <= len(ids) <= 2046:
                continue
            seen.add(digest)
            group = "/".join(name.parts[1:3])
            group_hash = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16)
            split = "validation" if group_hash % 10 == 0 else "train"
            local = "/".join(name.parts[1:])
            row = {"text":text, "id":local, "sha256":digest, "language":name.suffix[1:],
                   "source":f"https://github.com/mdn/learning-area/blob/{version}/{local}", "license":"CC0-1.0"}
            outputs[split].write(json.dumps(row, ensure_ascii=False) + "\n")
            stats[split]["documents"] += 1
            stats[split]["body_tokens"] += len(ids)

    assert all(value["documents"] for value in stats.values()), stats
    manifest = dict(repository="mdn/learning-area", revision=version, license="CC0-1.0",
                    archive_sha256=(work/"learning-area.sha256").read_text().split()[0], stats=stats)
    (staged/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    staged.rename(target)

packing={}
for split in stats:
    dataset = build_dataset(str(target/(split+".jsonl")),"pretrain",tokenizer,2048)
    packing[split] = dict(blocks=len(dataset), cache_files=dataset.cache_files)
(target/"packing_report.json").write_text(json.dumps(packing,indent=2)+"\n")
print("CACHE_COMPLETE",json.dumps(stats),target,flush=True)
