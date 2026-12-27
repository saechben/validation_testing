"""Optional, local-only Qwen3 inference. No ML imports on the demo path."""

import hashlib
import json
import os
from importlib.metadata import version


def alphabet_by_position(height, width, digits):
    # Every cell has exactly the same choices, including the given cells.
    row = [digits]
    for _ in range(width - 1):
        row.extend([" ", digits])
    return row + (["\n"] + row) * (height - 1)


def format_sampler(mx, tokenizer, positions):
    tokens = {}
    for symbol in set("".join(positions)):
        ids = tokenizer.encode(symbol, add_special_tokens=False)
        if len(ids) != 1 or tokenizer.decode(ids) != symbol:
            raise ValueError("expected single-token digits and separators")
        tokens[symbol] = ids[0]
    choices = iter([[tokens[s] for s in allowed] for allowed in positions])

    def sample(logprobs):
        # MLX prefetches one step past the requested output length.
        allowed = mx.array(next(choices, [tokenizer.eos_token_id]))
        scores = mx.take(logprobs, allowed, axis=-1)
        return mx.take(allowed, mx.argmax(scores, axis=-1))

    return sample


def load_local(path, max_tokens):
    path = path.resolve()
    if not path.is_dir():
        raise ValueError("supply an existing local MLX directory")
    config = json.loads((path / "config.json").read_text())
    if ("model_file" in config or config.get("model_type") != "qwen3"
            or config.get("quantization", {}).get("bits") != 4):
        raise ValueError("expected built-in Qwen3 with MLX 4-bit weights")
    weights = sorted(path.glob("model*.safetensors"))
    if not weights:
        raise ValueError("missing local model weights")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import mlx.core as mx
    from mlx_lm import load, stream_generate

    mx.set_memory_limit(1536 * 1024**2)
    mx.set_cache_limit(64 * 1024**2)
    model, tokenizer = load(str(path), model_config={"model_file": None},
                            tokenizer_config={"trust_remote_code": False, "local_files_only": True})
    settings = dict(thinking=False, temperature=0, sha256={},
                    versions={p: version(p) for p in ("mlx", "mlx-lm", "transformers", "tokenizers")})
    for file in weights + sorted(path.glob("*.json")) + sorted(path.glob("*.jinja")):
        with file.open("rb") as f:
            settings["sha256"][file.name] = hashlib.file_digest(f, "sha256").hexdigest()

    def generate(messages, shape):
        limit, sampler = max_tokens, None
        if shape:
            positions = alphabet_by_position(*shape)
            if len(positions) > limit:
                raise ValueError("insufficient output budget")
            limit = len(positions)
            sampler = format_sampler(mx, tokenizer, positions)
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                            enable_thinking=False)
        if len(ids) + limit > min(2048, config["max_position_embeddings"]):
            raise ValueError("prompt and completion exceed context budget")
        for part in stream_generate(model, tokenizer, prompt=ids, max_tokens=limit, sampler=sampler):
            yield part.text, part.prompt_tokens, part.generation_tokens

    return generate, settings
