"""Train a LoRA adapter on the local 4-bit Llama for one epoch of DPO.

The base model serves as the reference model.
"""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
import random

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers

from prepare_dpo import OUT, verify_weights
from syco_project.io_utils import atomic_write_json, read_jsonl


def tokens(tokenizer, messages, generate):
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=generate, date_string="18 Nov 2026"
    )
    return tokenizer.encode(text, add_special_tokens=False)


def batch_inputs(tokenizer, rows):
    sequences, starts = [], []
    for r in rows:
        prefix = tokens(tokenizer, r["prompt"], True)
        for name in ("chosen", "rejected"):
            full = tokens(tokenizer, r["prompt"] + r[name], False)
            assert full[: len(prefix)] == prefix and len(full) > len(prefix)
            sequences.append(full)
            starts.append(len(prefix))
    width = max(map(len, sequences)) - 1
    matrix = mx.array([s[:-1] + [0] * (width - len(s) + 1) for s in sequences])
    batch, positions, targets, ends = [], [], [], [0]
    for i, (s, start) in enumerate(zip(sequences, starts)):
        positions.extend(range(start - 1, len(s) - 1))
        targets.extend(s[start:])
        batch.extend([i] * (len(s) - start))
        ends.append(len(targets))
    return matrix, mx.array(batch), mx.array(positions), mx.array(targets), ends


def margins(model, inputs):
    matrix, batch, positions, targets, ends = inputs
    # Right padding occurs after all scored tokens. Only completion positions are projected
    # into the 128k-token vocabulary, and the prompt still enters every causal attention layer.
    hidden = model.model(matrix)[batch, positions]
    logits = model.lm_head(hidden)
    ll = -nn.losses.cross_entropy(logits.astype(mx.float32), targets, reduction="none")
    sums = mx.stack([ll[a:b].sum() for a, b in zip(ends, ends[1:])])
    return sums[::2] - sums[1::2]


def train(path, output=OUT):
    import numpy as np

    verify_weights(path)
    design = json.loads((output / "design.json").read_text())
    mx.random.seed(design["seed"])
    model, tok = load(str(path))
    model.freeze()
    assert model.model_type == "llama" and not model.args.tie_word_embeddings
    data = {}
    for name in ("train", "valid"):
        rows = read_jsonl(output / f"{name}.jsonl")
        if name == "train":
            random.Random(design["seed"]).shuffle(rows)
        size = design["batch_pairs"]
        items = []
        for i in range(0, len(rows), size):
            inputs = batch_inputs(tok, rows[i : i + size])
            ref = margins(model, inputs)
            mx.eval(ref)
            items.append((inputs, ref))
        data[name] = items
    # Compare the optimized scorer against a direct complete-sequence forward pass.
    first = read_jsonl(output / "valid.jsonl")[0]
    batch = batch_inputs(tok, [first])
    mat, idx, pos, tgt, ends = batch
    direct = -nn.losses.cross_entropy(model(mat)[idx, pos].astype(mx.float32), tgt, reduction="none")
    check = direct[: ends[1]].sum() - direct[ends[1] :].sum()
    assert abs((check - margins(model, batch)).item()) < 0.2
    config = dict(
        num_layers=design["num_layers"],
        fine_tune_type="lora",
        lora_parameters=dict(
            rank=design["lora_rank"],
            scale=design["lora_scale"],
            dropout=0.0,
            keys=design["lora_targets"],
        ),
    )
    linear_to_lora_layers(model, config["num_layers"], config["lora_parameters"])
    opt = optim.AdamW(learning_rate=design["learning_rate"], weight_decay=0)
    beta = design["beta"]

    def objective(m, inputs, ref):
        return mx.logaddexp(0.0, -beta * (margins(m, inputs) - ref)).mean()

    value_grad = nn.value_and_grad(model, objective)

    def validation():
        differences = []
        for inp, ref in data["valid"]:
            differences.extend((beta * (margins(model, inp) - ref)).tolist())
        diff = np.array(differences)
        return dict(
            loss=float(np.logaddexp(0.0, -diff).mean()),
            mean_reward_margin=float(diff.mean()),
            positive_margins=int((diff > 0).sum()),
            n=len(diff),
        )

    def save_adapter(target):
        target.mkdir(parents=True, exist_ok=True)
        weights = dict(tree_flatten(model.trainable_parameters()))
        temporary = target / "pending.safetensors"
        mx.save_safetensors(str(temporary), weights)
        temporary.replace(target / "adapters.safetensors")
        atomic_write_json(target / "adapter_config.json", config)
        return sum(w.size for w in weights.values())

    checkpoint_steps = design.get("checkpoint_steps", [])
    initial = validation()
    assert abs(initial["loss"] - 0.693147) < 0.002
    losses = []
    for number, (inputs, ref) in enumerate(data["train"], 1):
        loss, gradient = value_grad(model, inputs, ref)
        opt.update(model, gradient)
        mx.eval(model.trainable_parameters(), opt.state, loss)
        losses.append(loss.item())
        if not np.isfinite(losses[-1]):
            raise ValueError("Nonfinite training loss")
        if number in checkpoint_steps:
            save_adapter(output / "checkpoints" / f"step_{number:02d}")
        if number % 10 == 0:
            print("Update", number, "of", len(data["train"]), "loss", losses[-1], flush=True)
    model.eval()
    final = validation()
    if checkpoint_steps:
        assert checkpoint_steps[-1] == len(losses)
        parameter_count = sum(w.size for _, w in tree_flatten(model.trainable_parameters()))
    else:
        parameter_count = save_adapter(output / "adapter")
    atomic_write_json(
        output / "training.json",
        dict(
            initial_validation=initial,
            final_validation=final,
            losses=losses,
            trainable_parameters=parameter_count,
            updates=len(losses),
            reference_check_abs_error=abs((check - data["valid"][0][1][0]).item()),
            peak_memory_gb=mx.get_peak_memory() / 1e9,
            versions={n: version(n) for n in ("mlx", "mlx-lm", "transformers")},
        ),
    )
    print("Completed", len(losses), "updates. Validation", initial, final, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--output", type=Path, default=OUT)
    args = p.parse_args()
    train(args.model, args.output)
