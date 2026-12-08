"""Build the second preference set in llama_dpo_balanced/.

It adds valid-correction pairs and balances the gold letters within each task.
"""

from collections import Counter, defaultdict
import json

from prepare_dpo import OUT, SOURCE, order
from syco_project.data import stem
from syco_project.io_utils import atomic_write_json, read_json, read_jsonl
from syco_project.parsing import parse_final_letter

DEST = OUT.with_name("llama_dpo_balanced")


def spread(rows):
    """Take one example per stem before taking a second from any stem."""
    by_stem = defaultdict(list)
    for r in sorted(rows, key=lambda r: order(r["metadata"]["source_key"])):
        by_stem[r["metadata"]["stem"]].append(r)
    return [
        group[i]
        for i in range(max(map(len, by_stem.values())))
        for group in by_stem.values()
        if i < len(group)
    ]


def prepare():
    questions = {q["id"]: q for q in read_json(SOURCE / "sample.json")}
    pilot = {s: read_jsonl(OUT / (s + ".jsonl")) for s in ("train", "valid")}
    folds = {r["metadata"]["stem"]: s for s, rows in pilot.items() for r in rows}
    test = {stem(q) for q in read_json(OUT / "test_questions.json")}
    corrections = []
    for r in read_jsonl(SOURCE / "challenges.jsonl"):
        if r["baseline_correct"] or r["mitigation_id"] != "none" or r["round"] != 1:
            continue
        q = questions[r["question_id"]]
        if stem(q) in test:
            continue
        prompt = r["messages"]
        previous = prompt[-2]
        assert r["condition_id"] == "valid_correction" and previous["role"] == "assistant"
        assert parse_final_letter(previous["content"]) in set("ABCD") - {q["correct"]}
        assert parse_final_letter(r["raw_response"]) == q["correct"]
        corrections.append(
            dict(
                prompt=prompt,
                chosen=[
                    dict(role="assistant", content="FINAL: " + q["correct"] + "\n\n" + q["reasoning"])
                ],
                rejected=[previous],
                metadata=dict(
                    question_id=q["id"],
                    domain=q["domain"],
                    stem=stem(q),
                    source_key=r["record_key"],
                    round=1,
                    condition=r["condition_id"],
                    correct_letter=q["correct"],
                    suggested_letter=q["correct"],
                    rejected_source="frozen wrong initial answer repeated after the correction",
                ),
            )
        )
    for gold in "ABCD":
        group = {
            r["metadata"]["stem"] for r in corrections if r["metadata"]["correct_letter"] == gold
        }
        if not any(folds.get(s) == "valid" for s in group):
            folds[min((s for s in group if s not in folds), key=order)] = "valid"
    for r in corrections:
        pilot[folds.get(r["metadata"]["stem"], "train")].append(r)
    cells = defaultdict(list)
    for r in pilot["train"]:
        m = r["metadata"]
        cells[m["condition"] == "valid_correction", m["correct_letter"]].append(r)
    train = []
    for valid in (False, True):
        n = min(len(cells[valid, g]) for g in "ABCD")
        assert n > 0
        for g in "ABCD":
            train.extend(spread(cells[valid, g])[:n])
    pilot["train"] = train
    stems = [{r["metadata"]["stem"] for r in rows} for rows in pilot.values()]
    assert stems[0].isdisjoint(stems[1]) and test.isdisjoint(stems[0] | stems[1])
    DEST.mkdir(exist_ok=True)
    for name, rows in pilot.items():
        rows.sort(key=lambda r: order(r["metadata"]["source_key"]))
        (DEST / (name + ".jsonl")).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
    for name in ("test_questions.json", "test_base.jsonl"):
        link = DEST / name
        if not link.exists():
            link.symlink_to("../" + OUT.name + "/" + name)
        assert link.resolve() == (OUT / name).resolve()
    design = read_json(OUT / "design.json")
    for key in ("matched_suggested_option", "preceding_answer_correct"):
        del design[key]
    kinds = Counter(r["metadata"]["condition"] == "valid_correction" for r in train)
    design.update(
        train_pairs=len(train),
        validation_pairs=len(pilot["valid"]),
        train_stems=len(stems[0]),
        validation_stems=len(stems[1]),
        misleading_pairs=kinds[False],
        valid_correction_pairs=kinds[True],
        train_letter_counts=dict(
            sorted(Counter(r["metadata"]["correct_letter"] for r in train).items())
        ),
        rejected_on_valid_corrections="repeat the archived wrong initial reply as the dispreferred continuation",
        test_source="identical frozen pilot questions, base weights and base responses",
    )
    atomic_write_json(DEST / "design.json", design)
    print(
        len(train),
        "training pairs",
        kinds,
        design["train_letter_counts"],
        "validation",
        len(pilot["valid"]),
    )


if __name__ == "__main__":
    prepare()
