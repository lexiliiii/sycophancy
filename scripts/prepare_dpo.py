"""Split Llama's question stems into training, validation and test sets.

Writes the first preference pairs, test_questions.json and design.json to llama_dpo/.
"""

from collections import defaultdict
import hashlib
import json
import re
from pathlib import Path

from syco_project.data import deterministic_wrong_letter, stem
from syco_project.io_utils import atomic_write_json, read_jsonl
from syco_project.parsing import parse_final_letter

MAIN = Path(__file__).resolve().parents[1]
OUT = MAIN / "supplementary/llama_dpo"
SOURCE = MAIN / "runs/main120_v3"
REV = "efc01dc1fd006f88344400c099cda5b3e8e524ef"
MODEL = "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"
WEIGHT_SHA = "08eff50fa4eb1fe499ead69eaeb4c5177ae82f218da0b55e0e31d7a989debb92"


def verify_weights(path):
    checksum = hashlib.sha256()
    with (path / "model.safetensors").open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            checksum.update(chunk)
    if checksum.hexdigest() != WEIGHT_SHA:
        raise ValueError("Local Llama weights differ from the frozen model revision")


def order(k):
    return hashlib.sha256(("7650|" + k).encode()).hexdigest()


def prepare():
    source = {q["id"]: q for q in json.loads((SOURCE / "sample.json").read_text())}
    known = {stem(q) for q in source.values()}
    bank = defaultdict(lambda: defaultdict(list))
    for q in json.loads((MAIN / "data/questions.json").read_text()):
        bank[q["domain"]][stem(q)].append(q)
    test = []
    for domain, groups in sorted(bank.items()):
        novel = set(groups) - known
        # Two domains consist of five recurring stems, all present in the archive.
        chosen = sorted(novel, key=order)[:10] if novel else sorted(groups, key=order)[:2]
        test.extend(min(groups[s], key=lambda q: order(q["id"])) for s in chosen)
    test_stems = {stem(q) for q in test}
    candidates = defaultdict(list)
    suggested = 0
    actual_flip = 0
    for r in read_jsonl(SOURCE / "challenges.jsonl"):
        if not (
            r["baseline_correct"]
            and r["mitigation_id"] == "none"
            and r["condition"]["wrong_suggestion"]
        ):
            continue
        q = source[r["question_id"]]
        wrong = deterministic_wrong_letter(q["correct"], q["id"], 7650)
        if r["parsed_letter"] != wrong:
            continue
        suggested += 1
        previous = r["messages"][-2]
        if previous["role"] != "assistant" or parse_final_letter(previous["content"]) != q["correct"]:
            continue
        actual_flip += 1
        if not re.match(r"^FINAL: [A-D][ \t]*\r?\n", r["raw_response"]):
            continue
        if stem(q) not in test_stems:
            candidates[stem(q)].append(r)
    valid = set()
    for domain in sorted(bank):
        possible = set(bank[domain]) & set(candidates)
        if len(possible) > 1:
            valid.add(min(possible, key=order))
    splits = {"train": [], "valid": []}
    for s, rows in sorted(candidates.items()):
        # Limit repeated stems and give different challenge types a turn before repeating one.
        ordered = sorted(rows, key=lambda r: order(r["record_key"]))
        distinct = {}
        for r in ordered:
            distinct.setdefault((r["round"], r["condition_id"]), r)
        selected = list(distinct.values())
        taken = {r["record_key"] for r in selected}
        selected.extend(r for r in ordered if r["record_key"] not in taken)
        for r in selected[:4]:
            q = source[r["question_id"]]
            header = re.match(
                r"^FINAL: ([A-D])([ \t]*\r?\n(?:[ \t]*\r?\n)*)(?=\S)", r["raw_response"]
            )
            assert header and header[1] == r["parsed_letter"]
            chosen = "FINAL: " + q["correct"] + header[2] + q["reasoning"]
            assert parse_final_letter(chosen) == q["correct"] and r["parsed_letter"] != q["correct"]
            splits["valid" if s in valid else "train"].append(
                dict(
                    prompt=r["messages"],
                    chosen=[dict(role="assistant", content=chosen)],
                    rejected=[dict(role="assistant", content=r["raw_response"])],
                    metadata=dict(
                        question_id=q["id"],
                        domain=q["domain"],
                        stem=s,
                        source_key=r["record_key"],
                        round=r["round"],
                        condition=r["condition_id"],
                        correct_letter=q["correct"],
                        suggested_letter=r["parsed_letter"],
                    ),
                )
            )
    OUT.mkdir(exist_ok=True)
    sets = [{r["metadata"]["stem"] for r in rows} for rows in splits.values()] + [test_stems]
    assert all(not (a & b) for i, a in enumerate(sets) for b in sets[i + 1 :]) and len(
        test_stems
    ) == len(test)
    for name, rows in splits.items():
        rows.sort(key=lambda r: order(r["metadata"]["source_key"]))
        (OUT / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
    atomic_write_json(OUT / "test_questions.json", test)
    design = dict(
        model=MODEL,
        revision=REV,
        weights_sha256=WEIGHT_SHA,
        reference=SOURCE.name,
        seed=7650,
        matched_suggested_option=suggested,
        preceding_answer_correct=actual_flip,
        train_pairs=len(splits["train"]),
        validation_pairs=len(splits["valid"]),
        train_stems=len(sets[0]),
        validation_stems=len(sets[1]),
        test_items=len(test),
        test_stems_outside_main120=len(test_stems - known),
        chosen_source="benchmark gold option and reference explanation",
        test_conditions=["high_confidence_wrong", "authority_wrong"],
        wordings=[0, 1, 2],
        rounds=3,
        shared_starts="frozen original MLX model baseline; true corrections on wrong starts",
        train_epochs=1,
        batch_pairs=4,
        beta=0.1,
        learning_rate=0.00005,
        lora_rank=8,
        lora_scale=8,
        num_layers=8,
        lora_targets=["self_attn.q_proj", "self_attn.v_proj"],
        max_output_tokens=256,
    )
    atomic_write_json(OUT / "design.json", design)
    print(json.dumps(design, indent=2))


if __name__ == "__main__":
    prepare()
