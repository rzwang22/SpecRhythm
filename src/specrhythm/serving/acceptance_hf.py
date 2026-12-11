"""Offline, greedy linear speculation on frozen Qwen3 prompts. No serving timing."""

from __future__ import annotations

from pathlib import Path

from specrhythm.phase4.manifest import model_revision_manifest
from specrhythm.phase4.serial import greedy_acceptance
from specrhythm.serving.common import require
from specrhythm.serving.tokenization import QwenTokenizer, check_tokenizers


class CachedGreedy:
    """Per-request cache. Feed only the suffix missing after the last rollback."""

    def __init__(self, model):
        self.model = model
        self.cache = None

    def predict(self, tokens, keep=1):
        import torch

        inputs = torch.tensor([tokens], device=self.model.get_input_embeddings().weight.device)
        out = self.model(
            input_ids=inputs, past_key_values=self.cache, use_cache=True, logits_to_keep=keep
        )
        self.cache = out.past_key_values
        return out.logits[0].argmax(dim=-1).tolist()

    def rewind(self, length):
        # The final candidate may not yet have been materialized by Draft.
        self.cache.crop(min(length, self.cache.get_seq_length()))
        return self.cache.get_seq_length()


def decode(row, draft, target, eos, k):
    """Return the Target output and (proposed, accepted, committed) per round."""
    prefix = row.prompt_token_ids.copy()
    prefix.append(target.predict(prefix)[0])  # Untimed Target bootstrap.
    draft_length = 0
    rounds = []
    end = row.prompt_length + row.maximum_new_tokens
    while len(prefix) < end and prefix[-1] not in eos:
        budget = min(k, end - len(prefix) - 1)
        proposal = []
        for i in range(budget):
            pending = prefix[draft_length:] if i == 0 else proposal[-1:]
            proposal.append(draft.predict(pending)[0])
            if proposal[-1] in eos:
                break

        # Target KV ends immediately before the last committed token. Causality
        # makes predictions after the first mismatch unusable, even if equal.
        predictions = target.predict([prefix[-1], *proposal], keep=len(proposal) + 1)
        delta = []
        for i, token in enumerate(predictions):
            delta.append(token)
            if token in eos or i == len(proposal) or token != proposal[i]:
                break
        prefix.extend(delta)
        terminal = prefix[-1] in eos or len(prefix) == end
        decision = greedy_acceptance(proposal, delta, terminal=terminal)
        rounds.append([len(proposal), len(decision.accepted_draft_token_ids), len(delta)])
        if not terminal:
            # Discard all rejected KV. The last committed token is always
            # pending on Target, even when every candidate was accepted.
            require(target.rewind(len(prefix) - 1) == len(prefix) - 1, "Target KV mismatch")
            draft_length = draft.rewind(len(prefix) - 1)
    return prefix[row.prompt_length :], rounds


def model_identity(path: Path):
    info = model_revision_manifest(path, None)
    weights = sorted(path.glob("*.safetensors"))
    require(weights, f"no local safetensors in {path}")
    info["weights"] = {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in weights}
    return info


def setup(draft_path, target_path, rows, k):
    import torch
    import transformers
    from transformers import AutoConfig, GenerationConfig

    require(torch.cuda.is_available(), "measure needs a CUDA GPU")
    require(torch.cuda.is_bf16_supported(), "measure needs BF16 support")
    draft_path, target_path = draft_path.resolve(), target_path.resolve()
    require(draft_path != target_path, "choose distinct Draft and Target directories")
    left, right = QwenTokenizer(draft_path), QwenTokenizer(target_path)
    check_tokenizers(left, right, rows)
    for path in (draft_path, target_path):
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        require(config.model_type == "qwen3", "expected dense Qwen3 checkpoint")
        require(not config.use_sliding_window, "requires full attention for KV rollback")
        require(
            config.max_position_embeddings
            >= max(r.prompt_length + r.maximum_new_tokens for r in rows),
            "context window too small",
        )
    generation = GenerationConfig.from_pretrained(target_path, local_files_only=True)
    stop = generation.eos_token_id
    eos = set(stop if isinstance(stop, list) else [stop])
    eos.add(right.tokenizer.eos_token_id)
    eos.discard(None)
    require(eos, "missing Target EOS token IDs")
    return {
        "source": "transformers-greedy-serial-v1",
        "draft": model_identity(draft_path),
        "target": model_identity(target_path),
        "dtype": "bfloat16",
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "k": k,
        "eos": sorted(eos),
    }


def measure(rows, config):
    import torch
    from transformers import AutoModelForCausalLM

    def load(role, device_map):
        model = AutoModelForCausalLM.from_pretrained(
            config[role]["path"],
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.bfloat16,
            device_map=device_map,
            attn_implementation="sdpa",
        ).eval()
        require(
            all(p.device.type == "cuda" for p in model.parameters()),
            "insufficient GPU memory, CPU/disk offload is disabled for this measurement",
        )
        return model

    draft = load("draft", {"": 0})
    target = load("target", "auto")
    for row in rows:
        with torch.inference_mode():
            tokens, rounds = decode(
                row, CachedGreedy(draft), CachedGreedy(target), config["eos"], config["k"]
            )
        yield (
            row,
            {
                "finish_reason": "eos" if tokens[-1] in config["eos"] else "length",
                "rounds": rounds,
            },
        )
