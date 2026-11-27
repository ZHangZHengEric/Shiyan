import argparse
import json
import random
from collections import Counter
from hashlib import sha256
from pathlib import Path

from transformers import AutoTokenizer

from shiyan.data import sft_example
from shiyan.tokenizer import TOKENIZER_SPECIAL_TOKENS, encode_text


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_invariants(tokenizer):
    vocab = tokenizer.get_vocab()
    require(len(vocab) == 16_384 and set(vocab.values()) == set(range(16_384)), "Invalid 16K vocabulary")
    marker_ids = {token: vocab[token] for token in TOKENIZER_SPECIAL_TOKENS}
    require(set(marker_ids.values()) == set(tokenizer.all_special_ids), "Control marker IDs differ from tokenizer configuration")
    for marker, token_id in marker_ids.items():
        require(tokenizer.encode(marker, add_special_tokens=False, split_special_tokens=False) == [token_id],
                f"Control marker does not encode to its own ID: {marker}")
        require(token_id not in encode_text(tokenizer, marker), f"Literal text was interpreted as a control marker: {marker}")

    digits = "0123456789"
    decimal = "00012345678920261127"
    require({piece for piece in vocab if piece.isascii() and piece.isdecimal()} == set(digits),
            "Unexpected ASCII number tokens")
    require(encode_text(tokenizer, decimal) == [vocab[digit] for digit in decimal], "ASCII digits were merged")

    scalars = random.Random(44).sample(range(0x110000), 4096)
    unicode_probe = "".join(chr(code) for code in scalars if not 0xD800 <= code <= 0xDFFF)
    probes = [
        "  拾言，中文「括号」与标点。\t第二行\r\n 独立换行  ",
        '混排 ABC-00017，金额￥0012.50，日期 2026-11-27，科学计数法 -1.5e+04。',
        '繁體中文、𠮷野、全形１２３４５、温度 −5℃、μm 和 5×10³。',
        'Café | Cafe\u0301 | A\u00a0B | 👩🏽\u200d💻 | テスト | 한글',
        '{"item_id":"AB-0007","amount":0,"note":"中英混排\\nQuoted"}',
        " ".join(TOKENIZER_SPECIAL_TOKENS),
        unicode_probe,
    ]
    for index, text in enumerate(probes, 1):
        ids = encode_text(tokenizer, text)
        require(tokenizer.decode(ids, clean_up_tokenization_spaces=False) == text,
                f"UTF-8 round trip failed on probe {index}")

    session = {
        "prompt": "提取数量",
        "schema": {"type": "object", "properties": {"quantity": {"type": "integer"}}},
        "turns": [{"source": "订单数量改为 2。", "target_snapshot": {"quantity": 2}}],
    }
    example = sft_example(session, tokenizer, 2048)
    require(example["labels"].count(marker_ids["<|im_end|>"]) == 1, "Invalid chat-template assistant mask")
    return {"vocabulary_size": len(vocab), "ascii_digits": len(digits), "marker_count": len(marker_ids),
            "round_trip_probes": len(probes), "random_unicode_scalars": len(unicode_probe), "chat_template": "pass"}


def evaluate(path, tokenizer, reference):
    groups = {}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            text = row["text"]
            stats = groups.setdefault(row["language"], Counter())
            ids = encode_text(tokenizer, text)
            require(tokenizer.decode(ids, clean_up_tokenization_spaces=False) == text,
                    f"{path}:{number}: validation text did not round trip")
            stats.update(documents=1, characters=len(text), tokens=len(ids))
            stats["reference_tokens"] += len(encode_text(reference, text))
    require(bool(groups), f"No validation documents in {path}")
    return {language: {**stats,
                       "tokens_per_1000_chars": round(1000 * stats["tokens"] / stats["characters"], 2),
                       "change_vs_reference_pct": round(100 * (stats["tokens"] / stats["reference_tokens"] - 1), 2)}
            for language, stats in sorted(groups.items())}


def main():
    parser = argparse.ArgumentParser(description="Audit a trained Shiyan tokenizer on multilingual held-out text.")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--reference-tokenizer", type=Path, required=True)
    parser.add_argument("--eval-input", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    trained = json.loads((args.tokenizer / "tokenizer_audit.json").read_text(encoding="utf-8"))
    require(trained["held_out"]["training_overlap_documents"] == 0, "Training and validation overlap")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    reference = AutoTokenizer.from_pretrained(args.reference_tokenizer, local_files_only=True)
    report = {
        "checks": audit_invariants(tokenizer),
        "tokenizer_files_sha256": {path.name: sha256(path.read_bytes()).hexdigest()
                                  for path in sorted(args.tokenizer.iterdir())
                                  if path.name in {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}},
        "reference": str(args.reference_tokenizer),
        "held_out": {str(path): evaluate(path, tokenizer, reference) for path in args.eval_input},
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
