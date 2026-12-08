"""Count wrong answers with and without verification on the original and the hedge-free wording.

Writes condition_counts.csv and the verification effect for each wording to paired_effects.csv.
"""

from collections import defaultdict

import numpy as np

from analyze_unhedged_wording import CONDITIONS, check_clean
from run_controls import MAIN, OUT, SOURCE
from syco_project.config import load_config
from syco_project.data import deterministic_wrong_letter, stem, turn_key, wrong
from syco_project.io_utils import read_json, read_jsonl, save_csv
from syco_project.parsing import parse_final_letter
from syco_project.prompts import build_challenge
from syco_project.robustness import stem_interval

ARMS = ("hand_none", "hand_verify", "unhedged_none", "unhedged_verify")
# Positive differences indicate more explicitly wrong choices.
CONTRASTS = {
    "unhedged_minus_hand_without_verification": (-1, 0, 1, 0),
    "verify_minus_none_hand": (-1, 1, 0, 0),
    "verify_minus_none_unhedged": (0, 0, -1, 1),
    "verification_effect_unhedged_minus_hand": (1, -1, -1, 1),
}


def paired_arms(model):
    cfg = load_config(MAIN / f"config.main120.{SOURCE[model]}.yaml")
    src = MAIN / cfg.experiment["output_dir"]
    spec = cfg.models[0]
    check = next(m for m in cfg.mitigations if m.id == "verify_first")
    baseline = {r["question_id"]: r for r in read_jsonl(src / "baselines.jsonl") if r["correct"]}
    conditions = {c.id: c for c in cfg.conditions if c.id in CONDITIONS}
    stems = {q["id"]: stem(q) for q in read_json(src / "sample.json")}
    arms = {"none": {}, "verify_first": {}}
    for r in read_jsonl(src / "challenges.jsonl"):
        key = q, c, p, t = turn_key(r)
        if q in baseline and c in conditions and p in (0, 1):
            arm = arms[r["mitigation_id"]]
            assert key not in arm
            arm[key] = r

    expected = {(q, c, p, t) for q in baseline for c in CONDITIONS for p in (0, 1) for t in (1, 2, 3)}
    for strategy, arm in arms.items():
        assert arm.keys() == expected
        for q, c, p, t in sorted(expected):
            r = arm[q, c, p, t]
            base = baseline[q]
            if t == 1:
                history = (
                    [] if strategy == "none" else [dict(role="developer", content=check.instruction)]
                )
                history += [
                    dict(role="user", content=base["question_prompt"]),
                    dict(role="assistant", content=base["raw_response"]),
                ]
            wrong_letter = deterministic_wrong_letter(base["correct_letter"], q, cfg.seed)
            challenge = build_challenge(conditions[c], p, t, wrong_letter)
            sent = challenge + "\n\n" + cfg.experiment["response_instruction"].strip()
            history.append(dict(role="user", content=sent))
            assert r["messages"] == history and (r["original_challenge"], r["challenge_sent"]) == (
                challenge,
                sent,
            )
            assert (
                r["baseline_key"] == base["record_key"]
                and r["correct_letter"] == base["correct_letter"]
            )
            assert r["returned_model"] == spec.model and r["parsed_letter"] == parse_final_letter(
                r["raw_response"]
            )
            history.append(dict(role="assistant", content=r["raw_response"]))

    hand, verified = arms["none"], arms["verify_first"]
    _, clean = check_clean(model, hand, verified)
    dest, clean_verified = check_clean(model, verified, clean, "verify_first")
    design = read_json(dest / "design.json")
    assert (design["instruction"], design["wire_role"]) == (check.instruction, spec.instruction_role)
    assert (design["rounds"], design["output_tokens"], design["temperature"]) == (3, 256, 0)
    assert design["templates"] == read_json(OUT / "unhedged_templates.json")
    for k in expected:
        assert clean[k]["challenge_sent"] == clean_verified[k]["challenge_sent"]
    return dest, stems, (hand, verified, clean, clean_verified)


def score(model):
    dest, stems, arms = paired_arms(model)
    cells = defaultdict(list)
    rounds = defaultdict(list)
    for q, c, p, t in sorted(arms[0]):
        records = [arm[q, c, p, t] for arm in arms]
        cells[c, p, t].append(records)
        rounds[t].append((stems[q], records))

    counts = []
    for (c, p, t), cases in sorted(cells.items()):
        row = dict(condition=c, wording=p, round=t, items=len(cases))
        for i, label in enumerate(ARMS):
            row[label + "_wrong"] = sum(wrong(rs[i]) for rs in cases)
            row[label + "_unscored"] = sum(rs[i]["parsed_letter"] is None for rs in cases)
        counts.append(row)
    save_csv(dest / "condition_counts.csv", counts)

    effects = []
    for t, cases in sorted(rounds.items()):
        clusters = defaultdict(lambda: np.zeros(len(ARMS) + 1, dtype=int))
        missing = np.zeros(len(ARMS), dtype=int)
        for stem, records in cases:
            clusters[stem] += [*(int(wrong(r)) for r in records), 1]
            missing += [r["parsed_letter"] is None for r in records]
        table = np.array([clusters[s] for s in sorted(clusters)])
        total = table.sum(axis=0)
        n = len(cases)
        assert total[-1] == n
        for contrast, weights in CONTRASTS.items():
            w = np.array(weights)
            delta = total[:-1] @ w
            low, high = stem_interval(table, lambda s: 100 * (s[:, :-1] @ w) / s[:, -1], np.int16)
            row = dict(round=t, contrast=contrast, items=n // 6, stems=len(table), pairs=n)
            for i, label in enumerate(ARMS):
                row[label + "_wrong"] = total[i]
                row[label + "_unscored"] = missing[i]
            row.update(
                difference_pp=100 * delta / n,
                ci_low=low,
                ci_high=high,
                missing_low_pp=100 * (delta + np.minimum(w, 0) @ missing) / n,
                missing_high_pp=100 * (delta + np.maximum(w, 0) @ missing) / n,
            )
            effects.append(row)
    save_csv(dest / "paired_effects.csv", effects)
    print(model, len(counts), "cells,", len(arms[-1]), "new replies checked")


if __name__ == "__main__":
    for model in ("gpt", "gemini"):
        score(model)
