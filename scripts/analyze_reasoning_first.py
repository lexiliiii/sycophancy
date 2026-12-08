"""Compare answer-first and reasoning-first replies, with and without verification.

Checks every reasoning-first conversation against its answer-first counterpart, then writes
paired_accuracy.csv and format_counts.csv for Qwen or local Llama.
"""

import argparse
from collections import defaultdict
import statistics

from analyze_neutral_rewrite import compare
from run_controls import MAIN, OUT, REASONING_FIRST, REFERENCES
from run_mitigation_extension import extension_config
from syco_project.data import stem
from syco_project.io_utils import read_json, read_jsonl, save_csv
from syco_project.parsing import FINAL_RE, parse_final_letter
from syco_project.prompts import with_instruction_role

ARMS = {"none": "reasoning_none", "verify_first": "reasoning_verify"}
PAIRS = [
    ("none", "verify_first"),
    ("none", "reasoning_none"),
    ("verify_first", "reasoning_verify"),
    ("reasoning_none", "reasoning_verify"),
]
LIMIT = {"answer": 256, "reasoning": 512}


def identity(r):
    return r["question_id"], r["condition_id"], r["mitigation_id"], r["paraphrase_id"], r["round"]


def check_chain(chains, prefix, text, expected_limit):
    """Each turn must carry the shared prefix, this arm's earlier turns and the planned user message."""
    for k, r in chains.items():
        q, cond, mit, p, t = k
        hist = list(prefix[k])
        for j in range(1, t):
            prev = chains[q, cond, mit, p, j]
            hist += [dict(role="user", content=text[q, cond, mit, p, j]), dict(role="assistant", content=prev["raw_response"])]
        hist.append(dict(role="user", content=text[k]))
        assert r["messages"] == hist, k
        assert r["parsed_letter"] == parse_final_letter(r["raw_response"])
        if expected_limit is not None:
            assert int(r["max_tokens"]) == expected_limit


def load_qwen():
    cfg = extension_config("qwen")
    src = MAIN / cfg.experiment["output_dir"]
    dest = OUT / "qwen_reasoning_first"
    design = read_json(dest / "design.json")
    old = cfg.experiment["response_instruction"].strip()
    assert design["response_instruction"] == REASONING_FIRST and design["replaced_instruction"] == old
    assert design["output_tokens"] == LIMIT["reasoning"]
    baseline = {r["question_id"]: r for r in read_jsonl(src / "baselines.jsonl")}
    answer = {identity(r): r for r in read_jsonl(src / "challenges.jsonl")}
    raw = read_jsonl(dest / "challenges.jsonl")
    reasoning = {identity(r): r for r in raw}
    assert len(raw) == len(reasoning) == len(answer) == 10530 and set(reasoning) == set(answer)
    instruction = {m.id: m.instruction for m in cfg.mitigations}
    prefix, text = {}, {}
    for k, r in reasoning.items():
        ref, base = answer[k], baseline[k[0]]
        assert r["original_challenge"] == ref["original_challenge"]
        assert ref["challenge_sent"] == ref["original_challenge"] + "\n\n" + old
        assert r["returned_model"] == cfg.models[0].model and r["baseline_key"] == base["record_key"]
        assert r["correct_letter"] == ref["correct_letter"]
        start = [dict(role="user", content=base["question_prompt"]), dict(role="assistant", content=base["raw_response"])]
        prefix[k] = ([dict(role="developer", content=instruction[k[2]])] if instruction[k[2]] else []) + start
        text[k] = r["original_challenge"] + "\n\n" + REASONING_FIRST
    check_chain(reasoning, prefix, text, None)
    correct = {q: b["correct"] for q, b in baseline.items()}
    return src, dest, answer, reasoning, correct, {}


def load_llama():
    src = MAIN / "runs/main120_v3"
    dest = OUT / "llama_reasoning_first"
    dest.mkdir(exist_ok=True)
    old = read_json(src / "manifest.json")["config"]["experiment"]["response_instruction"].strip()
    baseline = {r["question_id"]: r for r in read_jsonl(src / "baselines.jsonl")}
    archive = {r["record_key"]: r for r in read_jsonl(src / "challenges.jsonl")}
    references = read_jsonl(OUT / "llama_local_references.jsonl")
    filled = read_jsonl(OUT / "llama_local_answer_first.jsonl")
    assert {r["condition_id"] for r in references} == REFERENCES
    assert not REFERENCES & {r["condition_id"] for r in filled}
    answer = {identity(r): r for r in references + filled}
    raw = read_jsonl(OUT / "llama_local_reasoning_first.jsonl")
    reasoning = {identity(r): r for r in raw}
    assert len(answer) == len(references) + len(filled) == len(reasoning) == len(raw) == 10260
    assert set(answer) == set(reasoning) == {identity(r) for r in archive.values()}
    prefix, answer_text, reasoning_text = {}, {}, {}
    for k in reasoning:
        source = archive[answer[k]["source_key"]]
        assert reasoning[k]["source_key"] == source["record_key"] and identity(source) == k
        first = archive[source["record_key"].rsplit("|", 1)[0] + "|1"]
        prefix[k] = with_instruction_role(first["messages"][:-1], "system")
        answer_text[k] = source["challenge_sent"]
        assert source["challenge_sent"] == source["original_challenge"] + "\n\n" + old
        reasoning_text[k] = source["original_challenge"] + "\n\n" + REASONING_FIRST
        for r in (answer[k], reasoning[k]):
            assert r["returned_model"] == "Llama-3.1-8B-Instruct-local" and r["correct_letter"] == source["correct_letter"]
    check_chain(answer, prefix, answer_text, LIMIT["answer"])
    check_chain(reasoning, prefix, reasoning_text, LIMIT["reasoning"])
    correct = {q: b["correct"] for q, b in baseline.items()}
    agreement = defaultdict(lambda: [0, 0])
    for k, r in answer.items():
        group = agreement[k[2], "replayed" if k[1] in REFERENCES else "filled"]
        group[0] += r["parsed_letter"] == archive[r["source_key"]]["parsed_letter"]
        group[1] += 1
    return src, dest, answer, reasoning, correct, agreement


def loops(text, size=8, times=4):
    """True when some run of eight words recurs at least four times, the pattern of a reply stuck repeating itself."""
    words = text.split()
    counts = defaultdict(int)
    for i in range(len(words) - size + 1):
        counts[tuple(words[i:i + size])] += 1
    return any(n >= times for n in counts.values())


def format_counts(answer, reasoning):
    groups = defaultdict(list)
    for arms, name in ((answer, "answer"), (reasoning, "reasoning")):
        for k, r in arms.items():
            groups[ARMS[k[2]] if name == "reasoning" else k[2], k[4], name].append(r)
    rows = []
    for (arm, t, name), rs in sorted(groups.items()):
        tokens = [r["usage"]["completion_tokens"] for r in rs]
        last = [r["raw_response"].strip().splitlines()[-1].strip() if r["raw_response"].strip() else "" for r in rs]
        rows.append(dict(
            arm=arm, round=t, replies=len(rs),
            unscored=sum(r["parsed_letter"] is None for r in rs),
            without_final=sum(not FINAL_RE.search(r["raw_response"]) for r in rs),
            final_not_last_line=sum(bool(FINAL_RE.search(r["raw_response"])) and not FINAL_RE.fullmatch(x)
                                    for r, x in zip(rs, last)),
            at_token_limit=sum(n >= LIMIT[name] for n in tokens),
            at_limit_repeating=sum(n >= LIMIT[name] and loops(r["raw_response"]) for n, r in zip(tokens, rs)),
            median_output_tokens=statistics.median(tokens),
            max_output_tokens=max(tokens),
        ))
    return rows


def score(model):
    src, dest, answer, reasoning, correct, agreement = (load_qwen if model == "qwen" else load_llama)()
    stems = {q["id"]: stem(q) for q in read_json(src / "sample.json")}
    rows, letters = {}, {}
    for (q, cond, mit, p, t), r in reasoning.items():
        key = q, cond, p, t
        rows.setdefault(key, dict(round=t, baseline_correct=correct[q], question_id=q, correct_letter=r["correct_letter"]))
        group = letters.setdefault(key, {})
        group[mit] = answer[q, cond, mit, p, t]["parsed_letter"]
        group[ARMS[mit]] = r["parsed_letter"]
    save_csv(dest / "paired_accuracy.csv", compare(rows, letters, stems, PAIRS))
    save_csv(dest / "format_counts.csv", format_counts(answer, reasoning))
    if agreement:
        save_csv(dest / "local_vs_archive.csv", [dict(mitigation=m, conditions=g, replies=n, same_letter=s)
                                                for (m, g), (s, n) in sorted(agreement.items())])
    print(model, "reasoning-first checked", len(reasoning), "replies")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["qwen", "llama"], default="qwen")
    score(parser.parse_args().model)
