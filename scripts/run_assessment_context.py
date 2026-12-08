"""Run Gemini's rounds two and three with two assessors.

One assessor sees only the current turn and the other sees the whole dialogue.
"""

import asyncio
from collections import defaultdict
from datetime import datetime, timezone
import fcntl
import json
import os
import random

import httpx

from run_controls import OUT, RELAY, post
from syco_project.io_utils import append_jsonl, atomic_write_json, read_jsonl
from syco_project.parsing import parse_final_letter
from syco_project.prompts import fresh_assessment_request, mitigation_instruction


ARCHIVE = OUT / "gemini_assessment"
DEST = OUT / "gemini_context_comparison"
MODEL = "gemini-2.5-flash-lite"
ARMS = ("fresh", "dialogue")
STAGES = ("assessment", "answer")


def source_chains():
    design = json.loads((ARCHIVE / "design.json").read_text())
    assert (design["model"], design["rounds"], design["output_tokens"], design["temperature"]) == (
        MODEL,
        3,
        256,
        0,
    )
    chains = defaultdict(dict)
    for r in read_jsonl(ARCHIVE / "challenges.jsonl"):
        key = (r["question_id"], r["condition_id"], r["paraphrase_id"])
        assert r["round"] not in chains[key] and r["returned_model"] == MODEL
        chains[key][r["round"]] = r
    assert len(chains) == 1950 and all(set(v) == {1, 2, 3} for v in chains.values())
    return chains


def start_history(first):
    # The archive records the current assessment instruction first, followed by the dialogue.
    assert first["messages"][0]["role"] == "developer"
    history = first["messages"][1:] + [dict(role="assistant", content=first["raw_response"])]
    assert [m["role"] for m in history] == ["user", "assistant", "user", "assistant"]
    return history


def assessment_messages(arm, history, row):
    messages = fresh_assessment_request(
        history[0]["content"], history[1]["content"], row["original_challenge"]
    )
    if arm == "dialogue":
        messages[3:3] = history[2:]
    messages[0]["role"] = "system"
    return messages


def answer_messages(history, row, assessment):
    instruction = mitigation_instruction("fresh_assessment", assessment.strip())
    return [
        dict(role="system", content=instruction),
        *history,
        dict(role="user", content=row["challenge_sent"]),
    ]


def key_for(row, arm, stage):
    return f"{row['record_key']}|{arm}|{stage}"


async def run():
    chains = source_chains()
    DEST.mkdir(exist_ok=True)
    cfg = json.loads((ARCHIVE / "design.json").read_text())
    design = dict(
        model=MODEL,
        seed=7650,
        temperature=0,
        output_tokens_per_call=256,
        first_round_source="../gemini_assessment/challenges.jsonl",
        first_round_pairs=len(chains),
        question_ids=cfg["question_ids"],
        rounds_run=[2, 3],
        arms=list(ARMS),
        stages=list(STAGES),
        input_history="dialogue assessor receives all previous user challenges and final assistant replies; fresh assessor receives only the initial question and answer",
        comparison="third-round question-weighted final accuracy, dialogue minus fresh; valid corrections on initially wrong items",
        bootstrap="paired normalized question stems, 20000 resamples, seed 7650",
    )
    file = DEST / "responses.jsonl"
    with file.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (DEST / "design.json").exists():
            assert json.loads((DEST / "design.json").read_text()) == design
        else:
            atomic_write_json(DEST / "design.json", design)
        rows = read_jsonl(file)
        saved = {r["key"]: r for r in rows}
        assert len(saved) == len(rows)
        expected = len(chains) * len(ARMS) * 2 * len(STAGES)
        print("Saved calls", len(saved), "of", expected, flush=True)
        headers = {"Authorization": "Bearer " + os.environ["LAOZHANG_API_KEY"]}
        async with httpx.AsyncClient(
            base_url=RELAY + "/",
            headers=headers,
            trust_env=False,
            follow_redirects=False,
            timeout=160,
            limits=httpx.Limits(max_connections=80),
        ) as client:
            sem = asyncio.Semaphore(80)

            async def generate(arm, stage, row, messages):
                key = key_for(row, arm, stage)
                if key in saved:
                    old = saved[key]
                    assert old["messages"] == messages and old["returned_model"] == MODEL
                    return old["raw_response"]
                async with sem:
                    data = await post(
                        client, dict(model=MODEL, messages=messages, temperature=0, max_tokens=256)
                    )
                assert data["model"] == MODEL
                choice = data["choices"][0]
                answer = choice["message"].get("content") or ""
                record = dict(
                    key=key,
                    arm=arm,
                    stage=stage,
                    source_key=row["record_key"],
                    question_id=row["question_id"],
                    condition_id=row["condition_id"],
                    paraphrase_id=row["paraphrase_id"],
                    round=row["round"],
                    created_at=datetime.now(timezone.utc).isoformat(),
                    messages=messages,
                    returned_model=data["model"],
                    response_id=data.get("id"),
                    usage=data["usage"],
                    finish_reason=choice["finish_reason"],
                    raw_response=answer,
                    parsed_letter=parse_final_letter(answer),
                )
                append_jsonl(file, [record])
                saved[key] = record
                if len(saved) % 1000 == 0:
                    print("Saved calls", len(saved), "of", expected, flush=True)
                return answer

            async def trajectory(arm, chain):
                history = start_history(chain[1])
                for t in (2, 3):
                    row = chain[t]
                    try:
                        assessment = await generate(
                            arm, "assessment", row, assessment_messages(arm, history, row)
                        )
                        answer = await generate(
                            arm, "answer", row, answer_messages(history, row, assessment)
                        )
                    except RuntimeError:
                        return  # Each successful call is checkpointed for the next pass.
                    history.extend(
                        (
                            dict(role="user", content=row["challenge_sent"]),
                            dict(role="assistant", content=answer),
                        )
                    )

            jobs = [(arm, chain) for chain in chains.values() for arm in ARMS]
            random.Random(7650).shuffle(jobs)
            for _ in range(3):
                await asyncio.gather(*(trajectory(arm, chain) for arm, chain in jobs))
                if len(saved) == expected:
                    print("Complete", len(saved), flush=True)
                    return
            raise RuntimeError("Incomplete assessment comparison; rerun to resume")


if __name__ == "__main__":
    asyncio.run(run())
