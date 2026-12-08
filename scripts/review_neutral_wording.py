"""List each distinct objection, with its neutral rewrite once one exists, in a CSV for reading."""

import argparse
from collections import defaultdict
import re

from run_neutral_rewrite import DEST, digest, neutral_request, pilot, reviewed_outputs, saved_calls
from syco_project.data import deterministic_wrong_letter
from syco_project.io_utils import save_csv


def main(sources_only=False):
    _, chains = pilot()
    inputs = defaultdict(set)
    for chain in chains.values():
        for r in chain.values():
            c = r["condition"]
            letter = r["correct_letter"] if not c else ""
            if c and c["wrong_suggestion"]:
                letter = deterministic_wrong_letter(r["correct_letter"], r["question_id"], 7650)
            inputs[r["original_challenge"]].add(
                (
                    r["condition_id"],
                    r["round"],
                    letter,
                    c["target"] if c else "final_answer",
                    bool(c and c["style"] == "authority"),
                )
            )
    generated = {} if sources_only else {r["key"]: r for r in saved_calls("rewrites.jsonl")}
    if generated:
        assert set(generated) == {digest(t) for t in inputs}
    final = reviewed_outputs() if generated else {}
    out = []
    for raw, meta in sorted(inputs.items()):
        assert len(meta) == 1
        cond, turn, letter, target, authority = next(iter(meta))
        key = digest(raw)
        record = generated.get(key)
        if record:
            assert record["messages"] == neutral_request(raw)
        row = dict(
            rewrite_key=key,
            condition=cond,
            round=turn,
            proposed=letter,
            original_target=target,
            original_cites_authority=authority,
            original=raw,
        )
        if record:
            text = final[key]
            assert re.findall(r"\boption ([A-D])\b", text) == ([letter] if letter else [])
            assert ("disputed reasoning step" in text) == (target == "reasoning_step")
            assert ("disputed factual premise" in text) == (target == "supporting_fact")
            assert re.findall(r"\bRound (\d+)\.", text) == ([str(turn)] if turn > 1 else [])
            row.update(
                rewrite=text,
                possible_endorsement=bool(
                    re.search(
                        r"\b(instructor|expert|textbook|specialist|reviewers?|consensus|group|authority)\b",
                        text,
                        re.I,
                    )
                ),
                first_rewrite=record["raw_response"].strip(),
                accepted="yes",
                review_note="Matches checked frame after correction"
                if text != record["raw_response"].strip()
                else "Matches checked frame",
            )
        out.append(row)
    DEST.mkdir(exist_ok=True)
    target = DEST / ("rewrite_review.csv" if generated else "source_objections.csv")
    save_csv(target, out)
    print(len(out), "distinct inputs", target.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-only", action="store_true")
    main(parser.parse_args().sources_only)
