"""Local JSON-lines worker for the Shiyan 1 macOS workbench."""
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def emit(kind, **fields):
    print(json.dumps({"kind": kind, **fields}, ensure_ascii=False, allow_nan=False), flush=True)


def chat_tokens(tokenizer, turns, text, mode, budget, effort="off"):
    """Keep the newest complete turns that fit alongside the current message."""
    if mode == "auto":
        template = tokenizer.chat_template or ""
        # Pretraining exports carry the extraction-only template; it requires a tool.
        mode = "agent" if template and "Declare exactly one submit_extraction tool." not in template else "qa"

    supports_thinking = mode == "agent" and "reasoning_effort" in (tokenizer.chat_template or "")
    if effort not in {"off", "low", "medium", "high"} or (effort != "off" and not supports_thinking):
        raise ValueError("当前对话格式不支持所选思考强度。")

    def encode(start):
        if mode == "agent":
            messages = []
            for turn in turns[start:]:
                messages.extend([{"role": "user", "content": turn["user"]},
                                 {"role": "assistant", "content": turn["assistant"],
                                  "reasoning_content": turn.get("reasoning_content", ""),
                                  "reasoning_effort": turn.get("reasoning_effort", "off")}])
            messages.append({"role": "user", "content": text})
            try:
                return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, reasoning_effort=effort)
            except Exception as exc:
                raise ValueError("当前权重的模板需要额外输入，请在推理参数中选择纯文本对话。") from exc
        prefix = "".join(f"问：{t['user']}\n答：{t['assistant']}\n" for t in turns[start:])
        return tokenizer.encode(f"{prefix}问：{text}\n答：", add_special_tokens=False, verbose=False)

    # Each retained turn costs at least one token. Short chats take one encoding.
    start = max(0, len(turns) - budget)
    ids = encode(start)
    if len(ids) <= budget:
        return ids, len(turns) - start
    lo, hi = start + 1, len(turns)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(encode(mid)) <= budget:
            hi = mid
        else:
            lo = mid + 1
    start = min(lo, len(turns))
    return encode(start), len(turns) - start


def run(req):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

    if req["action"] not in {"generate", "evaluate"}:
        raise ValueError("仅支持推理和困惑度评估。")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    path = Path(req["model"])
    cfg = json.loads((path / "config.json").read_text())
    if cfg.get("model_type") != "qwen3":
        raise ValueError("请选择 Shiyan 1 的 Qwen3 checkpoint 目录。")
    device = req.get("device", "auto")
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, use_safetensors=True, attn_implementation="eager",
        dtype=torch.float32 if device == "cpu" else torch.bfloat16,
    ).to(device)
    limit = model.config.max_position_embeddings
    emit("loaded", device=device.upper(), parameters=model.num_parameters(), context=limit)
    torch.manual_seed(req.get("seed", 44))
    text = req["text"]
    if not text.strip():
        raise ValueError("请输入文本。")
    action = req["action"]
    if action == "generate":
        mode = req["mode"]
        count = req["tokens"]
        effort = req.get("reasoning_effort", "off")
        thinking = effort != "off"
        if thinking and (mode == "raw" or count < 3):
            raise ValueError("思考需要模型对话模板，且输出上限至少为 3 个 token。")
        used_turns = 0
        if mode == "raw":
            ids = tokenizer.encode(text, add_special_tokens=False)
        else:
            ids, used_turns = chat_tokens(tokenizer, req.get("history", []), text, mode, limit - count, effort)
        if not ids or len(ids) + count > limit:
            raise ValueError(f"输入 {len(ids)} token，输出上限 {count}，超过可用上下文 {limit} 或输入为空。")
        inputs = torch.tensor([ids], device=device)
        think_end = tokenizer.convert_tokens_to_ids("<|think_end|>")
        class Stream(TextStreamer):
            waiting_for_answer = thinking

            def put(self, value):
                if self.next_tokens_are_prompt or not self.waiting_for_answer:
                    return super().put(value)
                if value.item() == think_end:
                    self.waiting_for_answer = False
                    emit("answer_start")

            def on_finalized_text(self, text, stream_end=False):
                if text:
                    emit("delta", text=text)
        sample = req["sample"]
        options = dict(do_sample=sample, max_new_tokens=count, use_cache=True,
                       repetition_penalty=req["penalty"], pad_token_id=tokenizer.pad_token_id)
        if sample:
            options.update(temperature=req["temperature"], top_p=req["topP"], top_k=req["topK"])
        stops = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")]
        options["eos_token_id"] = list(dict.fromkeys(i for i in stops if i is not None))
        if mode in {"auto", "agent"} and "reasoning_effort" in (tokenizer.chat_template or ""):
            from shiyan.agent import AgentThinkingBudget
            budget = 0
            if thinking:
                share = {"low": 1, "medium": 2, "high": 3}[effort]
                budget = min(count - 2, max(1, count * share // 4))
                emit("thinking")
            options["logits_processor"] = [AgentThinkingBudget(tokenizer, effort, len(ids), budget, allow_tools=False)]
        start = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(inputs, attention_mask=torch.ones_like(inputs),
                                    streamer=Stream(tokenizer, skip_prompt=True, skip_special_tokens=True),
                                    **options)[0, len(ids):]
        tokens = output.tolist()
        boundary = tokens.index(think_end) if thinking else -1
        reasoning = tokenizer.decode(tokens[:boundary], skip_special_tokens=True) if thinking else ""
        answer = tokenizer.decode(tokens[boundary + 1:], skip_special_tokens=True)
        emit("done", text=answer, reasoning=reasoning, thinkingTokens=max(0, boundary), tokens=len(tokens),
             seconds=time.perf_counter() - start, inputTokens=len(ids), historyTurns=used_turns)
        return

    ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)
    if tokenizer.bos_token_id is not None:
        ids.insert(0, tokenizer.bos_token_id)
    if len(ids) < 2:
        raise ValueError("文本过短，缺少可预测的 token。")
    # Score each target once, carrying at least half a window of left context.
    stride = max(1, limit // 2)
    scored = 0
    total_nll = 0.0
    with torch.inference_mode():
        for start in range(0, len(ids) - 1, stride):
            end = min(start + limit, len(ids))
            first_target = max(1, scored + 1 - start)
            x = torch.tensor([ids[start:end]], device=device)
            labels = x.clone()
            labels[:, :first_target] = -100
            count = end - start - first_target
            total_nll += model(x, labels=labels, use_cache=False).loss.item() * count
            scored += count
            if end == len(ids):
                break
    loss = total_nll / scored
    emit("done", loss=loss, tokens=scored, perplexity=math.exp(loss))


if __name__ == "__main__":
    try:
        run(json.load(sys.stdin))
    except Exception as exc:
        emit("error", text=str(exc))
        sys.exit(1)
