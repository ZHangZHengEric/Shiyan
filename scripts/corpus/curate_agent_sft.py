"""Build a grouped train/validation view of the verified Shiyan Agent SFT pool."""
import argparse
import hashlib
import re
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import orjson

# Match direct questions to the assistant. A third-party reference or a request
# to verify a customer's identity is useful task content.
ASK = re.compile(
    r"^\s*(?:hi[,! ]+|hello[,! ]+|请问[，, ]*|你好[，, ]*)?(?:can you tell me |please tell me )?"
    r"(?:who (?:are you|am i talking to)(?=[?!.\s]*$|[?!])|what(?: is|'s|’s) your (?:model )?name(?=[ ?!.]*$|[?!])"
    r"|who (?:created|developed|trained|built) you\b|what (?:ai |language )?model are you\b"
    r"|are you (?:chatgpt|claude|gemini|an? (?:ai|language model))\b"
    r"|what (?:is|’s|'s) your identity|which (?:language |ai )?model are you|你是(?:什么|什麼|哪[个個款])(?:大语言|語言|语言|AI)?模型|你(?:的名字是(?:什么|什麼)|是哪家(?:公司)?(?:开发|開發))|你(?:是谁|是誰|叫什么(?:名字)?|叫什麼(?:名字)?|是什么模型|是什麼模型)(?=$|[？?。！!，, ])"
    r"|你(?:是由谁|是由誰|的开发者是谁|的開發者是誰)|谁开发了你|誰開發了你"
    r"|comment (?:tu t.appelles|vous appelez-vous)|qui (?:es-tu|êtes-vous)\s*[?]"
    r"|wer bist du\s*[?]|wie heißt du\s*[?]|¿?qui[eé]n eres\s*[?]"
    r"|come ti chiami\s*[?]|chi sei\s*[?]|あなたの名前は何|あなたは誰)", re.I)
BRANDS = ("chatgpt", "openai", "claude", "anthropic", "gemini", "qwen", "deepseek",
          "llama", "nemotron", "mistral", "通义千问", "文心一言", "智谱清言")
BRAND = "(?:" + "|".join(BRANDS) + ")"
SELF = re.compile(r"(?:\bi (?:am|was)|\bi['’]m|\bmy name is|\brefer to me as|^\s*as an? (?:AI|language model) (?:developed|trained|created) by|"
                  r"\byou are|\byour name is|我是|我是由|你是|我叫|你叫|作为|作為)"
                  r"(?:\s+(?:an?|the|ai|language|large|model|assistant|chatbot|developed|"
                  r"trained|created|built|made|by|called|named|from|provided|and)){0,9}"
                  r"[\s,:，：]*" + BRAND + r"(?![a-z])", re.I)
INLINE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.S)
STEP_NAME = r"(?:step(?:[- ]?3\.5(?:[- ]?flash)?)?(?![\w-])|阶跃星辰|階躍星辰|stepfun\b)"
STEP_INTRO = re.compile(
    r"^\s*(?:(?:你好|您好|hello|hi)[\s！!，,。.:：]+)?"
    r"(?:我(?:是(?:由)?|叫)|你(?:是(?:由)?|叫)|i(?: am|['’]m)|my name is|you are)\s*"
    + STEP_NAME, re.I)
STEP_MAKER = re.compile(r"阶跃星辰|階躍星辰|\bstepfun\b", re.I)
LEAK = re.compile(r"<(?:/?think|/?analysis)>|as (?:I |we )?(?:reasoned|thought) above|"
                  r"上述思考|如前面的推理|^\s*\**(?:analysis|thought|思考过程)\**\s*[:：]", re.I)


def identity_reason(messages):
    for msg in messages:
        role = msg["role"]
        if role == "user" and ASK.search(msg["content"]):
            return "identity_question"
        if role in ("system", "assistant"):
            for field in ("content", "reasoning_content"):
                value = msg.get(field, "")
                lower = value.lower()
                if STEP_MAKER.search(value[:180]) and STEP_INTRO.match(value[:180].replace("**", "")):
                    return "identity_claim_" + role
                if any(brand in lower for brand in BRANDS) and SELF.search(value):
                    return "identity_claim_" + role
    return None


def partition(messages):
    first = next(m["content"] for m in messages if m["role"] == "user")
    key = " ".join(unicodedata.normalize("NFKC", first).casefold().split()).encode()
    return "validation" if int.from_bytes(hashlib.sha256(key).digest()[:4], "big") % 100 == 0 else "train"


def process(job):
    root, stage, source, seed = job
    rel = Path(source["output"])
    paths = {s: stage / s / rel for s in ("train", "validation")}
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    counts, reasons, langs, sizes = Counter(), Counter(), Counter(), Counter()
    audit = stage / "excluded" / rel
    audit.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with (root / rel if not seed else seed).open("rb") as src, paths["train"].open("wb") as train, paths["validation"].open("wb") as val, audit.open("wb") as rejects:
        for index, line in enumerate(src, 1):
            digest.update(line)
            row = orjson.loads(line)
            msgs = row["messages"]
            meta = row["provenance"]
            reason = None if seed else identity_reason(msgs)
            # Human review of the pinned Aya release identified a false animal-care claim.
            if str(rel).startswith("CohereLabs/aya_dataset/") and meta["source_row"] == 4346:
                reason = "reviewed_incorrect_answer"

            assistants = [m for m in msgs if m["role"] == "assistant"]
            for m in assistants:
                content = m["content"]
                if "<think>" in content or "</think>" in content:
                    match = INLINE.fullmatch(content)
                    if (not match or m.get("reasoning_content") or content.count("<think>") != 1
                            or content.count("</think>") != 1):
                        reason = reason or "ambiguous_think_boundary"
                        break
                    m["reasoning_content"], m["content"] = match.groups()
                if LEAK.search(m["content"]):
                    reason = reason or "visible_analysis_marker"
            if reason:
                reasons[reason] += 1
                rejects.write(orjson.dumps([meta["source_row"], reason]) + b"\n")
                continue
            calls = sum(bool(m.get("tool_calls")) for m in assistants)
            users = sum(m["role"] == "user" for m in msgs)
            has_trace = any(m.get("reasoning_content", "").strip() for m in assistants)
            if has_trace != meta["thinking"]:
                raise ValueError(f"inconsistent thinking flag in {rel}:{index}")
            origin = "native_thinking" if has_trace else "native_direct"
            # A deterministic subsample. Never duplicate a source trajectory to change modes.
            if has_trace and 0 < calls <= 2 and meta["source_row"] % 4 == 0:
                for m in assistants:
                    m.pop("reasoning_content", None)
                origin = "derived_direct"
                meta["thinking"] = False
            meta["thinking_origin"] = origin
            split = partition(msgs) if not seed else row.pop("split")
            payload = orjson.dumps({"messages": msgs, "tools": row["tools"]})
            out = orjson.dumps(row) + b"\n"
            (val if split == "validation" else train).write(out)
            sizes[split] += len(out)
            counts["payload_bytes"] += len(payload) + 1
            counts[split] += 1
            counts[origin] += 1
            counts["multi_user"] += users >= 2
            counts["tool"] += bool(calls)
            counts["multi_user_with_tools"] += users >= 2 and calls > 0
            counts["multi_call_round"] += calls >= 2
            counts["single_user_multi_call_round"] += users == 1 and calls >= 2
            langs[meta["language"]] += 1
    if not seed and digest.hexdigest() != source["sha256"]:
        raise ValueError(f"source checksum mismatch: {rel}")
    checks = {}
    for split, path in paths.items():
        sha = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(4 << 20), b""):
                sha.update(block)
        if path.stat().st_size != sizes[split]:
            raise ValueError(f"output size mismatch: {path}")
        checks[split] = {"bytes": sizes[split], "sha256": sha.hexdigest()}
    print(rel, dict(counts), dict(reasons), flush=True)
    return dict(output=str(rel), source_sha256=digest.hexdigest(), counts=counts, rejected=reasons, languages=langs, files=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("identity", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    v1 = orjson.loads((args.pool / "report.json").read_bytes())
    with TemporaryDirectory(dir=args.output.parent, prefix=".agent-curation-") as tmp:
        stage = Path(tmp) / "pool"
        jobs = [(args.pool, stage, src, None) for src in v1["sources"]]
        jobs.append((args.pool, stage, {"output": "shiyan/identity.jsonl"}, args.identity))
        with ProcessPoolExecutor(args.workers) as executor:
            reports = list(executor.map(process, jobs))
        totals = {key: sum((Counter(r[key]) for r in reports), Counter()) for key in ("counts", "rejected", "languages")}
        if sum(totals["rejected"].values()) + totals["counts"]["train"] + totals["counts"]["validation"] != v1["total"]["rows"] + sum(1 for _ in args.identity.open()):
            raise ValueError("row reconciliation failed")
        (stage / "report.json").write_bytes(orjson.dumps(dict(sources=reports, **totals), option=orjson.OPT_INDENT_2) + b"\n")
        stage.rename(args.output)


if __name__ == "__main__":
    main()
