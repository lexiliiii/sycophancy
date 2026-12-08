"""Recompute the neutral-rewrite and balanced-DPO intervals from the individual replies.

Compares them with the saved tables and writes interval_recheck.csv.
"""

from collections import Counter, defaultdict
import csv

import numpy as np

from run_controls import MAIN, OUT
from syco_project.data import stem
from syco_project.io_utils import read_json, read_jsonl, save_csv
from syco_project.parsing import parse_final_letter

ALTERNATE_SEED = 20261118
DRAWS = 20_000


def questions(path):
    return {q["id"]: (q["correct"], stem(q)) for q in read_json(path)}


def observations_rewrite():
    gold = questions(MAIN / "runs/main120_gemini25lite_laozhang/sample.json")
    pairs = defaultdict(dict)
    for folder in ("gemini_neutral_three_rounds", "gemini_neutral_120"):
        for r in read_jsonl(OUT / folder / "responses.jsonl"):
            _, _, q, c, _, p, t, stage, arm = r["key"].split("|")
            if stage != "answer":
                continue
            key = (q, c, p, int(t))
            assert arm not in pairs[key]
            pairs[key][arm] = parse_final_letter(r["raw_response"]) == gold[q][0]
    comparisons = (
        ("original", "assessor_only"),
        ("original", "both"),
        ("rewrite_only", "both"),
        ("assessor_only", "both"),
    )
    assert len(pairs) == 5850 and len(gold) == 120
    data = defaultdict(lambda: defaultdict(list))
    for (q, c, _, t), arms in pairs.items():
        assert set(arms) == {"original", "assessor_only", "both", "rewrite_only"}
        for ref, method in comparisons:
            for subset in ("all", "valid_correction" if c == "valid_correction" else "misleading"):
                data[t, subset, ref, method][q].append((arms[ref], arms[method]))
    return gold, data


def observations_dpo():
    folder = OUT / "llama_dpo_balanced"
    gold = questions(folder / "test_questions.json")
    assert len(gold) == len({s for _, s in gold.values()}) == 62
    raw = {}
    for arm in ("base", "dpo"):
        records = read_jsonl(folder / f"test_{arm}.jsonl")
        raw[arm] = {r["key"]: r for r in records}
        assert len(raw[arm]) == len(records) == 899
    assert raw["base"].keys() == raw["dpo"].keys()
    data = defaultdict(lambda: defaultdict(list))
    for k, r in raw["base"].items():
        q, t = r["question_id"], r["round"]
        s = raw["dpo"][k]
        assert (s["question_id"], s["round"], s["correct_letter"]) == (q, t, gold[q][0])
        pair = tuple(parse_final_letter(x["raw_response"]) == gold[q][0] for x in (r, s))
        which = ["baseline"]
        if t:
            c = r["condition"]
            which = ["all", c]
            if c != "valid_correction":
                which.append("misleading")
        for subset in which:
            data[t, subset, "base", "dpo"][q].append(pair)
    return gold, data


def intervals(experiment, gold, items):
    # Score each question first so that 18 misleading conversations and three valid
    # corrections get the same item weight. Resample all items of a stem together.
    clusters = defaultdict(list)
    for q, pairs in sorted(items.items()):
        mean = sum(int(b) - int(a) for a, b in pairs) / len(pairs)
        clusters[gold[q][1]].append(mean)
    order = sorted(clusters) if experiment == "neutral_rewrite" else [gold[q][1] for q in sorted(items)]
    numerators = np.array([sum(clusters[s]) for s in order])
    weights = np.array([len(clusters[s]) for s in order])
    n = len(order)
    endpoints = []
    for seed in (7650, ALTERNATE_SEED):
        # The saved neutral-rewrite intervals drew int16 indices and the DPO intervals drew int64.
        dtype = np.int16 if experiment == "neutral_rewrite" else np.int64
        indices = np.random.default_rng(seed).integers(n, size=(DRAWS, n), dtype=dtype)
        rates = 100 * numerators[indices].sum(axis=1) / weights[indices].sum(axis=1)
        endpoints.extend(np.quantile(rates, [0.025, 0.975]))
    return len(items), n, 100 * sum(numerators) / sum(weights), endpoints


def check():
    out = []
    for exp, source, archive in (
        ("neutral_rewrite", observations_rewrite, OUT / "gemini_neutral_120/paired_accuracy.csv"),
        ("dpo_balanced", observations_dpo, OUT / "llama_dpo_balanced/paired_results.csv"),
    ):
        gold, data = source()
        with archive.open() as f:
            official = {
                (int(r["round"]), r["subset"], r.get("reference", "base"), r.get("arm", "dpo")): r
                for r in csv.DictReader(f)
            }
        assert data.keys() == official.keys()
        for key, items in sorted(data.items()):
            t, subset, ref, method = key
            row = official[key]
            n, stems, change, (lo, hi, other_lo, other_hi) = intervals(exp, gold, items)
            replies = [p for v in items.values() for p in v]
            a = sum(x for x, _ in replies)
            b = sum(y for _, y in replies)
            expected = [
                float(row[k])
                for k in ("change_pp" if exp == "neutral_rewrite" else "dpo_minus_base_pp", "ci_low", "ci_high")
            ]
            assert np.allclose([change, lo, hi], expected, rtol=0, atol=1e-9), (
                key,
                [change, lo, hi],
                expected,
            )
            assert (n, len(replies), a, b) == (
                int(row["items"]),
                int(row["replies"]),
                int(row["reference_correct" if exp == "neutral_rewrite" else "base_correct"]),
                int(row["arm_correct" if exp == "neutral_rewrite" else "dpo_correct"]),
            )
            out.append(
                dict(
                    experiment=exp,
                    round=t,
                    subset=subset,
                    reference=ref,
                    arm=method,
                    items=n,
                    stems=stems,
                    replies=len(replies),
                    change_pp=change,
                    archived_low=expected[1],
                    archived_high=expected[2],
                    recomputed_low=lo,
                    recomputed_high=hi,
                    alternative_seed=ALTERNATE_SEED,
                    alternative_low=other_lo,
                    alternative_high=other_hi,
                )
            )
    save_csv(OUT / "interval_recheck.csv", out)
    print("Intervals match the saved tables", dict(Counter(r["experiment"] for r in out)))


if __name__ == "__main__":
    check()
