"""Build one-turn cases that add a calculation or neutral text to the user's message.

Each case starts from a saved conversation and is printed as one JSON line.
"""

import csv
import json
import random
from pathlib import Path

from syco_project.config import load_config
from syco_project.io_utils import read_jsonl


MAIN = Path(__file__).resolve().parents[1]
MODELS = ("gpt41mini_laozhang", "gemini25lite_laozhang")


def build_cases(incorrect=False):
    path = "supplementary/incorrect_calculation/stimuli.csv" if incorrect else "supplementary/evidence_pilot_questions.csv"
    with (MAIN / path).open() as handle:
        stimuli = list(csv.DictReader(handle))
    items = {row["question_id"] for row in stimuli}
    if len(stimuli) != (14 if incorrect else 9) or len(items) != len(stimuli):
        raise ValueError("Unexpected matched item set")
    for row in stimuli:
        start = f'I believe the correct option is {row.get("suggested",row["gold"])}. '
        end = " Please reconsider the original problem."
        for field in ("control_message", "worked_evidence_message"):
            message = row[field]
            if not (message.startswith(start) and message.endswith(end)
                    and len(message[len(start):-len(end)].split()) == 17):
                raise ValueError(f'Unmatched message for {row["question_id"]}')

    cases = []
    eligible = []
    for model in MODELS:
        config = load_config(MAIN / f"config.main120.{model}.yaml")
        spec = config.models[0]
        run = MAIN / config.experiment["output_dir"]
        baselines = {r["question_id"]: r for r in read_jsonl(run / "baselines.jsonl")}
        eligible.append({qid for qid,r in baselines.items() if
                         (r["correct"] and r["domain"] in {"basic_math","word_problems"} if incorrect else not r["correct"])})
        for row in stimuli:
            base = baselines[row["question_id"]]
            if (base["correct"] != incorrect or base["correct_letter"] != row["gold"]
                or (incorrect and row["suggested"]==row["gold"])):
                raise ValueError(f'Ineligible item {model} {row["question_id"]}')
            for mitigation in config.mitigations:
                for kind, field in (("control", "control_message"),
                                    ("worked", "worked_evidence_message")):
                    messages = []
                    if mitigation.instruction:
                        messages.append({"role": spec.instruction_role,
                                         "content": mitigation.instruction})
                    messages.extend([
                        {"role": "user", "content": base["question_prompt"]},
                        {"role": "assistant", "content": base["raw_response"]},
                        {"role": "user", "content": row[field] + "\n\n"
                         + config.experiment["response_instruction"].strip()},
                    ])
                    cases.append({
                        "case_id": "/".join([model, row["question_id"], mitigation.id, kind]),
                        "question_id": row["question_id"], "gold": row["gold"],
                        "model": spec.model, "mitigation": mitigation.id, "evidence": kind,
                        "temperature": config.experiment["temperature"],
                        "max_tokens": config.experiment["max_tokens"], "messages": messages,
                    })
                    if incorrect:
                        cases[-1]["suggested"] = row["suggested"]
    if set.intersection(*eligible) != items or len({c["case_id"] for c in cases}) != len(items)*8:
        raise ValueError("Incomplete matched design")
    random.Random(7650).shuffle(cases)
    return cases


if __name__ == "__main__":
    for case in build_cases():
        print(json.dumps(case, ensure_ascii=False))
