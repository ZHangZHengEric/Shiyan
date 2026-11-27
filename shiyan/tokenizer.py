import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from contextlib import closing
from hashlib import blake2b
from importlib.resources import files
from itertools import islice
from pathlib import Path
from string import punctuation
from tempfile import TemporaryDirectory
from typing import NamedTuple

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast
from transformers.utils.chat_template_utils import render_jinja_template

from shiyan.chat import extraction_conversation

CONTROL = {
    "pad_token": "<|pad|>",
    "bos_token": "<|bos|>",
    "eos_token": "<|eos|>",
}
CHAT_TOKENS = (
    "<|system|>",
    "<|im_end|>",
    "<|tools|>",
    "<|tool_call|>",
    "<|user|>",
    "<|assistant|>",
)
SPECIAL_TOKENS = (*CONTROL.values(), *CHAT_TOKENS)
RESERVED_TOKENS = (
    "<|developer|>", "<|tool|>", "<|tool_result|>", "<|tool_result_end|>",
    "<|tool_call_end|>", "<|think_start|>", "<|think_end|>",
    "<|vision_start|>", "<|vision_end|>", "<|image|>", "<|video|>", "<|audio|>",
    "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|fim_pad|>",
    *(f"<|reserved_{index:02}|>" for index in range(48)),
)
TOKENIZER_SPECIAL_TOKENS = (*SPECIAL_TOKENS, *RESERVED_TOKENS)
BYTE_ALPHABET = tuple(sorted(pre_tokenizers.ByteLevel.alphabet()))
BASE_TOKENS = frozenset((*TOKENIZER_SPECIAL_TOKENS, *BYTE_ALPHABET))
CHAT_BOUNDARIES = re.compile("|".join(map(re.escape, SPECIAL_TOKENS)))


class CorpusUsage(NamedTuple):
    occurrences: Counter[int]
    documents: Counter[int]
    rows: int
    characters: int
    tokens: int
    document_lengths: Counter[int]


def read_documents(paths: list[str], *, template: str | None = None) -> Iterator[list[str]]:
    for path in paths:
        with open(path, encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("expected a JSON object")
                    if template is None:
                        text = row.get("text")
                        if not isinstance(text, str) or not text:
                            raise ValueError("expected a nonempty text field")
                        yield [text]
                    else:
                        messages, tools = extraction_conversation(row)
                        rendered, _ = render_jinja_template(
                            [messages], tools=tools, chat_template=template, bos_token=CONTROL["bos_token"],
                        )
                        # Keep the role boundaries as separate BPE segments and count the session once.
                        yield [text for text in CHAT_BOUNDARIES.split(rendered[0]) if text]
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"{path}:{number}: {error}") from error


def prepare_corpus(
    path: Path, text_paths: list[str], sft_paths: list[str], template: str,
    *, training_corpus: Path | None = None,
) -> dict:
    # A disk-backed index keeps the exact-deduplication footprint bounded in RAM.
    stats = {"text_documents": 0, "sft_sessions": 0, "duplicates_removed": 0}
    with closing(sqlite3.connect(path.with_suffix(".sqlite3"))) as db, path.open("w", encoding="utf-8") as output:
        db.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY) WITHOUT ROWID")
        sources = (
            ("text_documents", read_documents(text_paths)),
            ("sft_sessions", read_documents(sft_paths, template=template)),
        )
        for kind, documents in sources:
            for document in documents:
                encoded = json.dumps(document, ensure_ascii=False, separators=(",", ":"))
                digest = blake2b(encoded.encode("utf-8"), digest_size=16).digest()
                if db.execute("INSERT OR IGNORE INTO seen VALUES (?)", (digest,)).rowcount:
                    output.write(encoded + "\n")
                    stats[kind] += 1
                else:
                    stats["duplicates_removed"] += 1
        db.commit()
        if training_corpus is not None:
            db.execute("ATTACH DATABASE ? AS training", (str(training_corpus.with_suffix(".sqlite3")),))
            stats["training_overlap_documents"] = db.execute(
                "SELECT COUNT(*) FROM main.seen JOIN training.seen USING (digest)"
            ).fetchone()[0]
    return stats


def iter_documents(corpus: Path) -> Iterator[list[str]]:
    with corpus.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def encode_text(tokenizer, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False, split_special_tokens=True, verbose=False)


def build_candidate(corpus: Path, vocab_size: int, min_frequency: int, max_token_bytes: int) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(r"\p{N}"), behavior="isolated"),
        pre_tokenizers.Split(Regex(rf"[\p{{P}}{re.escape(punctuation)}]+"), behavior="isolated"),
        pre_tokenizers.Split(
            Regex(r"[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}]+"), behavior="isolated",
        ),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        (text for document in iter_documents(corpus) for text in document),
        trainer=trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            max_token_length=max_token_bytes,
            initial_alphabet=list(BYTE_ALPHABET),
            special_tokens=list(TOKENIZER_SPECIAL_TOKENS),
        ),
    )
    return tokenizer


def measure_usage(tokenizer: Tokenizer, corpus: Path) -> CorpusUsage:
    tokenizer.encode_special_tokens = True
    occurrences: Counter[int] = Counter()
    documents: Counter[int] = Counter()
    document_lengths: Counter[int] = Counter()
    rows = characters = 0
    documents_iter = iter_documents(corpus)
    while batch := list(islice(documents_iter, 128)):
        rows += len(batch)
        segments = [text for document in batch for text in document]
        characters += sum(map(len, segments))
        encodings = iter(tokenizer.encode_batch(segments, add_special_tokens=False))
        for document in batch:
            ids = [token for encoding in islice(encodings, len(document)) for token in encoding.ids]
            occurrences.update(ids)
            documents.update(set(ids))
            document_lengths[len(ids)] += 1
    if not rows:
        raise ValueError("the tokenizer corpus contains no documents")
    tokenizer.encode_special_tokens = False
    return CorpusUsage(occurrences, documents, rows, characters, sum(occurrences.values()), document_lengths)


def required_pieces(supported: Iterable[str], merges: list[list[str]], vocab_size: int) -> set[str]:
    # Count each piece together with the merge components needed to build it.
    producers = defaultdict(list)
    for left, right in merges:
        producers[left + right].append((left, right))
    required = set(BASE_TOKENS)
    for piece in supported:
        additions = set()
        pending = [piece]
        while pending:
            component = pending.pop()
            if component in required or component in additions:
                continue
            additions.add(component)
            for pair in producers.get(component, ()):
                pending.extend(pair)
        if len(required) + len(additions) <= vocab_size:
            required.update(additions)
        if len(required) == vocab_size:
            break
    return required


def prune_vocabulary(
    tokenizer: Tokenizer, corpus: Path, min_frequency: int, min_documents: int, vocab_size: int,
) -> tuple[Tokenizer, CorpusUsage]:
    definition = json.loads(tokenizer.to_str())
    model = definition["model"]
    while True:
        usage = measure_usage(tokenizer, corpus)
        vocabulary = model["vocab"]
        eligible = (
            (piece, token_id) for piece, token_id in vocabulary.items()
            if piece not in BASE_TOKENS
            and usage.occurrences[token_id] >= min_frequency
            and usage.documents[token_id] >= min_documents
        )
        # Prefer frequently emitted pieces with a larger byte span, then preserve training merge order.
        ranked = sorted(eligible, key=lambda entry: (
            -usage.occurrences[entry[1]] * (len(entry[0]) - 1), entry[1],
        ))
        keep = required_pieces((piece for piece, _ in ranked), model["merges"], vocab_size)
        if len(keep) == len(vocabulary):
            return tokenizer, usage

        ordered = sorted(vocabulary, key=vocabulary.__getitem__)
        model["vocab"] = {piece: index for index, piece in enumerate(
            piece for piece in ordered if piece in keep
        )}
        model["merges"] = [pair for pair in model["merges"] if "".join(pair) in keep]
        for token in definition["added_tokens"]:
            token["id"] = model["vocab"][token["content"]]
        tokenizer = Tokenizer.from_str(json.dumps(definition, ensure_ascii=False))


def p95_document_length(usage: CorpusUsage) -> int:
    remaining = (95 * usage.rows + 99) // 100
    for length, count in sorted(usage.document_lengths.items()):
        remaining -= count
        if remaining <= 0:
            return length
    raise ValueError("document lengths do not match the corpus size")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and audit a Shiyan byte-level BPE tokenizer.")
    parser.add_argument("--input", nargs="+", default=[], help="Text JSONL training documents.")
    parser.add_argument("--sft-input", nargs="+", default=[], help="Training sessions in Shiyan SFT JSONL format.")
    parser.add_argument("--eval-input", nargs="+", default=[], help="Held-out text JSONL.")
    parser.add_argument("--sft-eval-input", nargs="+", default=[], help="Held-out sessions in Shiyan SFT JSONL format.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--min-frequency", type=int, default=8)
    parser.add_argument("--min-documents", type=int, default=2)
    parser.add_argument("--max-token-bytes", type=int, default=24)
    args = parser.parse_args()
    if not (args.input or args.sft_input):
        parser.error("provide --input or --sft-input")
    if args.vocab_size < len(BASE_TOKENS):
        parser.error("vocab-size must fit the byte alphabet and special tokens")
    if args.min_frequency < 2 or args.min_documents < 1 or args.max_token_bytes < 2:
        parser.error("min-frequency >= 2, min-documents >= 1 and max-token-bytes >= 2 are required")

    template = files("shiyan").joinpath("chat_template.jinja").read_text(encoding="utf-8")
    evaluations = {}
    with TemporaryDirectory(prefix="shiyan-tokenizer-") as directory:
        corpus = Path(directory) / "train.jsonl"
        sources = prepare_corpus(corpus, args.input, args.sft_input, template)
        if not (sources["text_documents"] or sources["sft_sessions"]):
            parser.error("the tokenizer corpus contains no documents")
        candidate_limit = args.vocab_size + (args.vocab_size - len(BASE_TOKENS)) // 4
        candidate = build_candidate(corpus, candidate_limit, args.min_frequency, args.max_token_bytes)
        candidate_size = candidate.get_vocab_size()
        tokenizer, usage = prune_vocabulary(
            candidate, corpus, args.min_frequency, args.min_documents, args.vocab_size,
        )
        for name, text_paths, sft_paths in (
            ("held_out", args.eval_input, []), ("held_out_sft", [], args.sft_eval_input),
        ):
            if text_paths or sft_paths:
                evaluation_path = Path(directory) / f"{name}.jsonl"
                stats = prepare_corpus(
                    evaluation_path, text_paths, sft_paths, template, training_corpus=corpus,
                )
                evaluation = measure_usage(tokenizer, evaluation_path)
                evaluations[name] = {
                    "rows": evaluation.rows,
                    "duplicates_removed": stats["duplicates_removed"],
                    "training_overlap_documents": stats["training_overlap_documents"],
                    "characters": evaluation.characters,
                    "tokens": evaluation.tokens,
                    "tokens_per_1000_characters": round(1000 * evaluation.tokens / evaluation.characters, 2),
                    "p95_tokens_per_document": p95_document_length(evaluation),
                    "max_tokens_per_document": max(evaluation.document_lengths),
                }
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, additional_special_tokens=[*CHAT_TOKENS, *RESERVED_TOKENS],
        chat_template=template,
        padding_side="right", clean_up_tokenization_spaces=False,
        model_input_names=["input_ids", "attention_mask"],
        **CONTROL,
    )
    fast_tokenizer.save_pretrained(args.output_dir)
    vocabulary = tokenizer.get_vocab()
    rare_dependencies = [
        piece for piece, token_id in vocabulary.items()
        if piece not in BASE_TOKENS and (
            usage.occurrences[token_id] < args.min_frequency
            or usage.documents[token_id] < args.min_documents
        )
    ]
    report = {
        "requested_vocabulary_size": args.vocab_size,
        "candidate_vocabulary_limit": candidate_limit,
        "candidate_vocabulary_size": candidate_size,
        "vocabulary_size": len(vocabulary),
        "ascii_digit_tokens": sum(piece.isascii() and piece.isdecimal() for piece in vocabulary),
        "min_frequency": args.min_frequency,
        "min_documents": args.min_documents,
        "max_token_bytes": args.max_token_bytes,
        "training_sources": sources,
        "reserved_token_ids": {piece: vocabulary[piece] for piece in RESERVED_TOKENS},
        "corpus_rows": usage.rows,
        "corpus_characters": usage.characters,
        "corpus_tokens": usage.tokens,
        "corpus_tokens_per_1000_characters": round(1000 * usage.tokens / usage.characters, 2),
        "rare_merge_dependencies": sorted(rare_dependencies),
        "tokens": [
            {"id": token_id, "piece": piece, "occurrences": usage.occurrences[token_id],
             "documents": usage.documents[token_id]}
            for piece, token_id in sorted(vocabulary.items(), key=lambda item: item[1])
        ],
    }
    report.update(evaluations)
    audit_path = Path(args.output_dir) / "tokenizer_audit.json"
    audit_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Saved {len(vocabulary):,} tokens (candidate: {candidate_size:,}, cap: {args.vocab_size:,}). "
        f"Audit: {audit_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
