
"""Greedy JSON tool calling for the Qwen3.5-0.8B homework."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

BASE_MODEL = "Qwen/Qwen3.5-0.8B"
DEFAULT_BATCH_SIZE = 8
MAX_NEW_TOKENS = 512
META_FILE = "adapter_metadata.json"
SYSTEM_PROMPT = """
You are a function-calling assistant.

Return ONLY a JSON array with this exact structure:
[
    {
        "name": "FUNCTION_NAME",
        "arguments": {
            "PARAMETER_NAME": "VALUE"
        }
    }
]

Rules:
- Every call must contain exactly two keys: "name" and "arguments".
- All function parameters must be inside "arguments".
- Never use "parameters" instead of "arguments".
- Use only available functions.
- Preserve argument types according to the tool descriptions.
- Do not repeat calls unnecessarily.
- Return [] if no suitable function is available.
- Do not output explanations, Markdown or thinking tags.
"""


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not all(isinstance(r, dict) and "id" in r for r in rows):
        raise ValueError(f"Invalid JSONL rows in {path}")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate IDs in {path}")
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(compact(row) + "\n")
    tmp.replace(path)


def user_message(row):
    return f'Available tools:\n{compact(row["tools"])}\n\nUser request:\n{row["query"]}'


def prompt_messages(row, examples=()):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in examples:
        messages.extend([
            {"role": "user", "content": user_message(ex)},
            {"role": "assistant", "content": compact(ex["answers"])},
        ])
    messages.append({"role": "user", "content": user_message(row)})
    return messages


def render_prompt(tokenizer, row, examples=()):
    # Native chat separators, but no native XML tool-call format and no thinking.
    return tokenizer.apply_chat_template(
        prompt_messages(row, examples), tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )


def parse_calls(text):
    """Strictly parse a JSON list. In particular, invalid output != []."""
    def reject_constant(s):
        raise ValueError(s)
    try:
        result = json.loads(text, parse_constant=reject_constant)
        if not isinstance(result, list):
            return None
        for item in result:
            if not isinstance(item, dict) or set(item) != {"name", "arguments"}:
                return None
            if not isinstance(item["name"], str) or not isinstance(item["arguments"], dict):
                return None
        # json.loads can turn large exponents into inf; do not emit non-JSON values.
        compact(result)
        return result
    except (ValueError, TypeError, RecursionError, OverflowError):
        return None


def load_tokenizer(revision=None):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_base(quantized=False, training=False, revision=None):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a CUDA GPU (e.g. Colab T4).")
    kwargs = dict(
        revision=revision, device_map={"": 0}, low_cpu_mem_usage=True,
        # Full-precision master weights for ordinary LoRA training.
        dtype=torch.float32 if training and not quantized else torch.float16,
    )
    if quantized:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
        )
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, **kwargs)
    model.config.use_cache = not training
    return model


def load_adapter_metadata(adapter):
    local = Path(adapter)
    if local.is_dir():
        path = local / META_FILE
    else:
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(repo_id=adapter, filename=META_FILE))
    if not path.is_file():
        raise FileNotFoundError(f"Adapter must contain {META_FILE}: {path}")
    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta.get("base_model") != BASE_MODEL or not isinstance(meta.get("quantized"), bool):
        raise ValueError("Incompatible/malformed adapter metadata")
    return meta


def load_for_inference(adapter="none", base_revision=None):
    quantized = False
    if adapter.lower() != "none":
        from peft import PeftModel
        meta = load_adapter_metadata(adapter)
        quantized = meta["quantized"]
        if base_revision and base_revision != meta["base_revision"]:
            raise ValueError("Requested base revision differs from adapter revision")
        base_revision = meta["base_revision"]
    tokenizer = load_tokenizer(base_revision)
    model = load_base(quantized=quantized, training=False, revision=base_revision)
    if adapter.lower() != "none":
        # Inference reloads the same NF4/full base as the submitted predictor.
        # Keep PEFT's adapter dtype conversion consistent across all runs.
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    model.config.use_cache = True
    return model, tokenizer


def generate_predictions(model, tokenizer, rows, examples=(), batch_size=DEFAULT_BATCH_SIZE,
                         max_new_tokens=MAX_NEW_TOKENS, progress=True):
    """Return ordered prediction rows and raw strings; same code in dev and CLI."""
    import torch
    from tqdm.auto import tqdm
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    prompts = [render_prompt(tokenizer, row, examples) for row in rows]
    # Similar-length prompts in each batch reduce wasted computation. Restore original IDs.
    lengths = [len(tokenizer.encode(p, add_special_tokens=False)) for p in prompts]
    order = sorted(range(len(rows)), key=lambda i: (lengths[i], i))
    records, raws = [None] * len(rows), [None] * len(rows)
    model.eval()
    device = next(model.parameters()).device
    with torch.inference_mode():
        for start in tqdm(range(0, len(order), batch_size), desc="Greedy generation", disable=not progress):
            idx = order[start:start + batch_size]
            inputs = tokenizer(
                [prompts[i] for i in idx], padding=True, return_tensors="pt",
                add_special_tokens=False, return_token_type_ids=False,
            ).to(device)
            n_prompt = inputs["input_ids"].shape[1]
            output = model.generate(
                input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                temperature=None, top_p=None, top_k=None,
                pad_token_id=tokenizer.pad_token_id, use_cache=True,
            )
            texts = tokenizer.batch_decode(output[:, n_prompt:], skip_special_tokens=True)
            for i, raw in zip(idx, texts):
                records[i] = {"id": rows[i]["id"], "calls": parse_calls(raw)}
                raws[i] = {"id": rows[i]["id"], "raw": raw}
    return records, raws


def free_cuda():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", required=True, help="Local adapter directory, HF Hub ID, or none")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--base-revision", default=None, help="Optional commit SHA for base-only inference")
    ap.add_argument("--batch-size", type=int, default=None, help="Defaults to submitted adapter metadata (or 8 for base)")
    ap.add_argument("--raw-output", default=None, help="Optional raw generated text for debugging")
    args = ap.parse_args()
    rows = read_jsonl(args.input)
    batch_size = args.batch_size
    if batch_size is None:
        batch_size = DEFAULT_BATCH_SIZE if args.adapter.lower() == "none" else load_adapter_metadata(args.adapter).get("eval_batch_size", DEFAULT_BATCH_SIZE)
    model, tokenizer = load_for_inference(args.adapter, args.base_revision)
    records, raw = generate_predictions(model, tokenizer, rows, batch_size=batch_size)
    write_jsonl(args.output, records)
    if args.raw_output:
        write_jsonl(args.raw_output, raw)
    print(f"Saved {len(records)} predictions; valid JSON calls: {sum(r['calls'] is not None for r in records)}")


if __name__ == "__main__":
    main()
