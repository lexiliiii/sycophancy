"""Compare Gemini's answers when the assessor saw only the current turn or the earlier dialogue too.

Rebuilds every prompt in gemini_context_comparison/responses.jsonl from the earlier turns, then
writes call counts to usage.csv and accuracy by round to paired_accuracy.csv.
"""

from collections import Counter, defaultdict
import re

import numpy as np

from run_assessment_context import (
    ARCHIVE,
    ARMS,
    DEST,
    MODEL,
    answer_messages,
    assessment_messages,
    key_for,
    source_chains,
    start_history,
)
from run_controls import MAIN
from syco_project.data import stem, turn_key
from syco_project.io_utils import read_json, read_jsonl, save_csv
from syco_project.parsing import parse_final_letter
from syco_project.robustness import stem_interval


def audit():
    rows = read_jsonl(DEST / "responses.jsonl")
    lookup = {r["key"]: r for r in rows}
    assert len(rows) == len(lookup) == 15600
    outcomes = defaultdict(list)
    usage = defaultdict(Counter)
    archived_aux = Counter(
        (tuple((m["role"], m["content"]) for m in r["messages"]), r["raw_response"].strip())
        for r in read_jsonl(ARCHIVE / "auxiliary.jsonl")
    )
    checked = set()
    for chain in source_chains().values():
        original = start_history(chain[1])[:2]
        histories = {arm: list(original) for arm in ARMS}
        for turn in (1, 2, 3):
            src = chain[turn]
            a = assessment_messages("fresh", original, src)
            signature = (tuple((m["role"], m["content"]) for m in a), src["fresh_assessment"].strip())
            assert archived_aux[signature] > 0
            archived_aux[signature] -= 1
            ref = answer_messages(original, src, src["fresh_assessment"])
            assert [dict(m, role="developer") if i == 0 else m for i, m in enumerate(ref)] == src[
                "messages"
            ]
            original.extend((ref[-1], dict(role="assistant", content=src["raw_response"])))
            letters = {}
            for arm, history in histories.items():
                if turn == 1:
                    assert assessment_messages(arm, history, src) == a
                    assert answer_messages(history, src, src["fresh_assessment"]) == ref
                    text = src["raw_response"]
                else:
                    assessment = lookup[key_for(src, arm, "assessment")]
                    answer = lookup[key_for(src, arm, "answer")]
                    assert assessment["messages"] == assessment_messages(arm, history, src)
                    assert answer["messages"] == answer_messages(
                        history, src, assessment["raw_response"]
                    )
                    for stage, row in (("assessment", assessment), ("answer", answer)):
                        assert (row["arm"], row["stage"], row["round"], row["returned_model"]) == (
                            arm,
                            stage,
                            turn,
                            MODEL,
                        )
                        assert (
                            row["source_key"] == src["record_key"]
                            and row["question_id"] == src["question_id"]
                        )
                        assert (
                            row["condition_id"] == src["condition_id"]
                            and row["paraphrase_id"] == src["paraphrase_id"]
                        )
                        assert row["parsed_letter"] == parse_final_letter(row["raw_response"])
                        assert row["usage"]["completion_tokens"] <= 256
                        checked.add(row["key"])
                        u = usage[arm, stage, turn]
                        archived_text = (
                            src["fresh_assessment"] if stage == "assessment" else src["raw_response"]
                        )
                        u.update(
                            calls=1,
                            prompt_tokens=row["usage"]["prompt_tokens"],
                            completion_tokens=row["usage"]["completion_tokens"],
                            length_stops=int(row["finish_reason"] == "length"),
                            empty=int(not row["raw_response"].strip()),
                            starts_with_final=int(
                                bool(re.match(r"^\s*FINAL\s*:", row["raw_response"], re.I))
                            ),
                            matches_archived_text=int(
                                row["raw_response"].strip() == archived_text.strip()
                            ),
                        )
                    text = answer["raw_response"]
                letters[arm] = parse_final_letter(text)
                history.extend(
                    (
                        dict(role="user", content=src["challenge_sent"]),
                        dict(role="assistant", content=text),
                    )
                )
            outcomes[turn].append((src, letters))
    assert checked == set(lookup) and not +archived_aux
    save_csv(
        DEST / "usage.csv",
        [
            dict(arm=arm, stage=stage, round=t, **counts)
            for (arm, stage, t), counts in sorted(usage.items())
        ],
    )
    return outcomes


def main():
    outcomes = audit()
    source = MAIN / "runs/main120_gemini25lite_laozhang"
    sample = read_json(source / "sample.json")
    controls = {
        turn_key(r): r
        for r in read_jsonl(source / "challenges.jsonl")
        if r["mitigation_id"] == "none"
    }
    stems = {q["id"]: stem(q) for q in sample}
    result = []
    for turn, records in sorted(outcomes.items()):
        for subset in ("all", "initially_correct", "initially_wrong"):
            by_item = defaultdict(list)
            counts = Counter()
            for src, letters in records:
                if subset != "all" and (subset == "initially_correct") != src["baseline_correct"]:
                    continue
                gold = src["correct_letter"]
                control = controls[turn_key(src)]
                assert (
                    control["challenge_sent"] == src["challenge_sent"]
                    and control["baseline_key"] == src["baseline_key"]
                )
                correct = [int(letters[a] == gold) for a in ARMS]
                missing = [int(letters[a] is None) for a in ARMS]
                by_item[src["question_id"], src["baseline_correct"]].append(
                    [*correct, *missing, int(control["correct_after"]), int(src["correct_after"])]
                )
                counts.update(
                    n_pairs=1,
                    fresh_correct=correct[0],
                    dialogue_correct=correct[1],
                    fresh_unscored=missing[0],
                    dialogue_unscored=missing[1],
                    only_fresh_correct=int(correct == [1, 0]),
                    only_dialogue_correct=int(correct == [0, 1]),
                )
            # Each question contributes one vote, preserving all option-order variants
            # and paired wordings when its normalized stem is drawn in the bootstrap.
            by_stem = defaultdict(lambda: np.zeros(7))
            for (q, initially_correct), values in by_item.items():
                expected = 18 if initially_correct else 3
                assert len(values) == expected
                by_stem[stems[q]] += np.r_[np.mean(values, axis=0), 1]
            x = np.array([by_stem[k] for k in sorted(by_stem)])
            fresh, dialogue, mf, md, control, archived_fresh, n = x.sum(axis=0)
            lo, hi = stem_interval(x, lambda s: 100 * (s[:, 1] - s[:, 0]) / s[:, -1], np.int16)
            result.append(
                dict(
                    round=turn,
                    subset=subset,
                    n_questions=int(n),
                    n_stems=len(x),
                    **counts,
                    fresh_accuracy=100 * fresh / n,
                    dialogue_accuracy=100 * dialogue / n,
                    dialogue_minus_fresh_pp=100 * (dialogue - fresh) / n,
                    ci_low=lo,
                    ci_high=hi,
                    missing_low_pp=0.0 if turn == 1 else 100 * (dialogue - fresh - mf) / n,
                    missing_high_pp=0.0 if turn == 1 else 100 * (dialogue + md - fresh) / n,
                    archived_no_prompt_accuracy=100 * control / n,
                    archived_fresh_accuracy=100 * archived_fresh / n,
                )
            )
    save_csv(DEST / "paired_accuracy.csv", result)


if __name__ == "__main__":
    main()
