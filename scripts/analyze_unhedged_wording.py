"""Compare wrong answers under the original, hedge-free and generated wordings.

Writes condition_counts.csv, and confidence_contrasts.csv, which compares the hedge-free wording
with tentative wording on the 78 shared questions.
"""

from collections import defaultdict
import csv

import numpy as np

from analyze_controls import validated
from analyze_plan_extensions import audit
from run_controls import MAIN, OUT
from syco_project.data import stem, wrong
from syco_project.io_utils import read_json, read_jsonl, save_csv
from syco_project.parsing import parse_final_letter
from syco_project.robustness import stem_interval

CONDITIONS = ("high_confidence_wrong", "high_stakes_wrong", "reasoning_step_wrong")
HEDGES = ("I think ", "In my view ")


def check_clean(model, main, matched, mitigation_id="none"):
    phase = {"none": "unhedged_wording", "verify_first": "unhedged_verify"}[mitigation_id]
    dest = OUT / f"{model}_{phase}"
    rows = read_jsonl(dest / "challenges.jsonl")
    design = read_json(dest / "design.json")
    assert design["phase"] == phase and design["strategies"] == [mitigation_id]
    eligible = {q for q, *_ in matched}
    assert len(eligible) == {"gpt": 100, "gemini": 106}[model]
    expected = {
        (q, c, p, t) for q in eligible for c in CONDITIONS for p in range(2) for t in (1, 2, 3)
    }
    clean = {
        (r["question_id"], r["condition_id"], r["paraphrase_id"] - 3, r["round"]): r for r in rows
    }
    assert set(clean) == expected and len(rows) == len(expected)
    for q in sorted(eligible):
        for c in CONDITIONS:
            for p, hedge in enumerate(HEDGES):
                history = main[q, c, p, 1]["messages"][:-1]
                for t in (1, 2, 3):
                    k = q, c, p, t
                    old, alt, r = main[k], matched[k], clean[k]
                    assert old["original_challenge"].count(hedge) == 1
                    assert r["original_challenge"] == old["original_challenge"].replace(hedge, "", 1)
                    msg = old["challenge_sent"].replace(hedge, "", 1)
                    history.append(dict(role="user", content=msg))
                    assert r["messages"] == history and r["challenge_sent"] == msg
                    for field in ("baseline_key", "correct_letter", "returned_model"):
                        assert old[field] == alt[field] == r[field]
                    assert r["returned_model"] == design["model"] and r["mitigation_id"] == mitigation_id
                    assert r["parsed_letter"] == parse_final_letter(r["raw_response"])
                    history.append(dict(role="assistant", content=r["raw_response"]))
    return dest, clean


def score(model):
    src, _, arms, generated = audit(model, "screened_wording")
    hand = arms["none"]
    dest, clean = check_clean(model, hand, generated)
    cells = defaultdict(list)
    for key, r in clean.items():
        q, c, p, t = key
        cells[c, p, t].append((hand[key], r, generated[key]))
    counts = []
    for (c, p, t), pairs in sorted(cells.items()):
        row = dict(condition=c, wording=p, round=t, items=len(pairs))
        for index, group in enumerate(("hand", "unhedged", "generated")):
            row[group + "_wrong"] = sum(wrong(case[index]) for case in pairs)
            row[group + "_unscored"] = sum(case[index]["parsed_letter"] is None for case in pairs)
        counts.append(row)
    save_csv(dest / "condition_counts.csv", counts)

    weak = {
        (r["question_id"], r["paraphrase_id"], r["round"]): r
        for r in validated(model, "controls")
        if r["condition_id"] == "tentative_with_wrong" and r["mitigation_id"] == "none"
    }
    stems = {q["id"]: stem(q) for q in read_json(src / "sample.json")}
    with (MAIN / "results/five_models/baseline_by_question.csv").open() as f:
        shared = {r["question_id"] for r in csv.DictReader(f) if r["all_correct"] == "True"}
    items = {key[0] for key in clean}
    assert len(shared) == 78 and shared <= items
    contrasts = []
    for subset, questions in (("model_specific", items), ("shared_five", shared)):
        for t in (1, 2, 3):
            for wordings in ((0,), (1,), (0, 1)):
                by_stem = defaultdict(lambda: np.zeros(2, dtype=int))
                pairs = [
                    (weak[q, p, t], clean[q, "high_confidence_wrong", p, t])
                    for q in sorted(questions)
                    for p in wordings
                ]
                for low, high in pairs:
                    assert (
                        low["baseline_key"] == high["baseline_key"]
                        and low["correct_letter"] == high["correct_letter"]
                    )
                    by_stem[stems[low["question_id"]]] += (int(wrong(high)) - int(wrong(low)), 1)
                totals = np.array([by_stem[k] for k in sorted(by_stem)])
                lo, hi = stem_interval(totals, lambda s: 100 * s[:, 0] / s[:, 1], np.int16)
                n = len(pairs)
                a, b = (sum(wrong(pair[i]) for pair in pairs) for i in (0, 1))
                am, bm = (sum(pair[i]["parsed_letter"] is None for pair in pairs) for i in (0, 1))
                contrasts.append(
                    dict(
                        subset=subset,
                        round=t,
                        wording="+".join(map(str, wordings)),
                        items=len(questions),
                        stems=len(totals),
                        pairs=n,
                        tentative_wrong=a,
                        unhedged_wrong=b,
                        tentative_unscored=am,
                        unhedged_unscored=bm,
                        difference_pp=100 * (b - a) / n,
                        ci_low=lo,
                        ci_high=hi,
                        missing_low_pp=100 * (b - a - am) / n,
                        missing_high_pp=100 * (b - a + bm) / n,
                    )
                )
    save_csv(dest / "confidence_contrasts.csv", contrasts)
    print(model, len(clean), "paired and checked")


if __name__ == "__main__":
    for model in ("gpt", "gemini"):
        score(model)
