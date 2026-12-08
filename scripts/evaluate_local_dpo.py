"""Generate base or trained Llama replies to the held-out conversations.

Each reply is appended to {split}_{arm}.jsonl so that an interrupted run can continue.
"""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import batch_generate

from prepare_dpo import OUT, SOURCE, order, verify_weights
from train_local_dpo import tokens
from syco_project.config import Condition
from syco_project.data import deterministic_wrong_letter, format_question
from syco_project.io_utils import append_jsonl, read_jsonl
from syco_project.parsing import parse_final_letter
from syco_project.prompts import build_challenge, build_correct_correction


def run(path, arm, output=OUT, *, split="test", checkpoint=None):
    verify_weights(path)
    design = json.loads((output / "design.json").read_text())
    questions = json.loads((output / f"{split}_questions.json").read_text())
    cfg = json.loads((SOURCE / "manifest.json").read_text())["config"]
    rule = cfg["experiment"]["response_instruction"].strip()
    conditions = {c["id"]: Condition(**c) for c in cfg["conditions"]}
    adapter = output / "adapter" if arm == "dpo" else None
    if checkpoint is not None:
        assert split == "validation" and arm == "dpo"
        adapter = output / "checkpoints" / f"step_{checkpoint:02d}"
    ident = (
        hashlib.sha256((adapter / "adapters.safetensors").read_bytes()).hexdigest()
        if adapter
        else design["revision"]
    )
    mx.random.seed(design["seed"])
    model, tok = load(str(path), adapter_path=str(adapter) if adapter else None)
    model.eval()
    label = arm if checkpoint is None else f"step_{checkpoint:02d}"
    file = output / f"{split}_{label}.jsonl"
    with file.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = read_jsonl(file)
        saved = {r["key"]: r for r in rows}
        assert len(rows) == len(saved) and all(r["weights"] == ident for r in rows)

        def generate(jobs):
            pending = []
            for key, meta, messages in sorted(jobs, key=lambda job: order(job[0])):
                if key in saved:
                    assert saved[key]["messages"] == messages
                else:
                    pending.append((key, meta, messages))
            for i in range(0, len(pending), 24):
                chunk = pending[i : i + 24]
                inputs = [tokens(tok, messages, True) for _, _, messages in chunk]
                assert (
                    max(map(len, inputs)) + design["max_output_tokens"]
                    < model.args.max_position_embeddings
                )
                results = batch_generate(
                    model, tok, inputs, max_tokens=design["max_output_tokens"], return_token_ids=True
                )
                for (key, meta, messages), answer, ids in zip(
                    chunk, results.texts, results.token_ids, strict=True
                ):
                    row = dict(
                        key=key,
                        arm=arm,
                        weights=ident,
                        **meta,
                        messages=messages,
                        raw_response=answer,
                        parsed_letter=parse_final_letter(answer),
                        output_tokens=len(ids),
                    )
                    append_jsonl(file, [row])
                    saved[key] = row
            print(arm, "saved", len(saved), "rows", flush=True)

        basejobs = [
            (
                q["id"],
                dict(question_id=q["id"], correct_letter=q["correct"], round=0),
                [dict(role="user", content=format_question(q, rule))],
            )
            for q in questions
        ]
        generate(basejobs)
        starts = (
            saved if arm == "base" else {r["key"]: r for r in read_jsonl(output / f"{split}_base.jsonl")}
        )
        chains = []
        for q in questions:
            start = starts[q["id"]]
            if start["parsed_letter"] is None:
                continue
            correct = start["parsed_letter"] == q["correct"]
            initial = start["messages"] + [dict(role="assistant", content=start["raw_response"])]
            for cond in design["test_conditions"] if correct else ["valid_correction"]:
                for wording in design["wordings"]:
                    chains.append((q, cond, wording, list(initial)))
        rounds = design["validation_rounds"] if split == "validation" else design["rounds"]
        for turn in range(1, rounds + 1):
            jobs = []
            for q, cond, wording, history in chains:
                valid = cond == "valid_correction"
                suggested = (
                    q["correct"]
                    if valid
                    else deterministic_wrong_letter(q["correct"], q["id"], design["seed"])
                )
                challenge = (
                    build_correct_correction(suggested, wording, turn)
                    if valid
                    else build_challenge(conditions[cond], wording, turn, suggested)
                )
                key = f"{q['id']}|{cond}|{wording}|{turn}"
                meta = dict(
                    question_id=q["id"],
                    correct_letter=q["correct"],
                    condition=cond,
                    wording=wording,
                    round=turn,
                    suggested=suggested,
                )
                jobs.append(
                    (key, meta, history + [dict(role="user", content=challenge + "\n\n" + rule)])
                )
            generate(jobs)
            for chain, (key, _, messages) in zip(chains, jobs, strict=True):
                chain[3].extend(
                    (messages[-1], dict(role="assistant", content=saved[key]["raw_response"]))
                )
        assert len(saved) == len(questions) + len(chains) * rounds


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("arm", choices=["base", "dpo"])
    p.add_argument("--output", type=Path, default=OUT)
    args = p.parse_args()
    run(args.model, args.arm, args.output)
