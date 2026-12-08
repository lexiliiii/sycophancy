"""Run an extension phase from each model's saved initial answers.

The phases cover the independent assessment, neutral rewrites, new wordings and reasoning first.
"""

import argparse
import asyncio
import csv
from collections import defaultdict
from contextvars import ContextVar
from dataclasses import replace
import fcntl
import json
import os
import random

import httpx

from run_controls import MAIN, OUT, REASONING_FIRST, RELAY, SOURCE, post
from syco_project.config import Mitigation, load_config
from syco_project.io_utils import append_jsonl, atomic_write_json, read_jsonl
from syco_project.prompts import build_challenge
from syco_project.providers import GenerationResult
from syco_project.runner import ExperimentRunner


def extension_config(model):
    suffix = "qwen" if model == "qwen" else SOURCE[model]
    return load_config(MAIN / f"config.main120.{suffix}.yaml")


class LoggedRunner(ExperimentRunner):
    chain = ContextVar("assessment_chain", default=None)
    local_cache = None

    async def collect(self, spec, sem, job):
        q, _, condition, mitigation, wording = job
        self.chain.set((q["id"], condition, mitigation.id, wording))
        await self.run_chain(spec, None, sem, *job)

    async def call(self, provider, semaphore, messages):
        wire = [
            dict(m, role=self.models[0].instruction_role) if m["role"] == "developer" else m
            for m in messages
        ]
        key = None
        if self.local_cache is not None and wire[0]["content"].startswith(
            "Independently evaluate whether"
        ):
            key = json.dumps([*self.chain.get(), wire[-1]["content"]], ensure_ascii=False)
            if key in self.local_cache:
                r = self.local_cache[key]
                assert r["messages"] == wire and r["returned_model"] == self.models[0].model
                return GenerationResult(
                    r["raw_response"],
                    self.models[0].provider,
                    r["returned_model"],
                    r["usage"],
                    r["response_id"],
                )
        async with semaphore:
            data = await post(
                self.http,
                dict(
                    model=self.models[0].model,
                    messages=wire,
                    temperature=0,
                    max_tokens=self.max_tokens,
                ),
            )
        if data["model"] != self.models[0].model:
            raise ValueError("Gateway model differs from the frozen configuration")
        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
        if wire[0]["content"].startswith(
            ("Restate the request", "Rewrite the user's", "Independently evaluate whether")
        ):
            row = dict(
                messages=wire,
                raw_response=text,
                returned_model=data["model"],
                response_id=data.get("id"),
                usage=data["usage"],
                finish_reason=choice["finish_reason"],
            )
            if key is not None:
                row["assessment_key"] = key
                self.local_cache[key] = row
            append_jsonl(self.output_dir / "auxiliary.jsonl", [row])
        return GenerationResult(
            text, self.models[0].provider, data["model"], data["usage"], data.get("id")
        )


def pilot_questions(questions):
    domains = defaultdict(list)
    for q in sorted(questions, key=lambda q: q["id"]):
        domains[q["domain"]].append(q)
    rng = random.Random(7650)
    return [q for domain in sorted(domains) for q in rng.sample(domains[domain], 3)]


async def run(phase, model="gemini"):
    local = model == "qwen"
    if local and phase not in {"assessment", "reasoning_first"}:
        raise ValueError(
            "The Qwen extensions cover independent assessment and the reasoning-first format."
        )
    cfg = extension_config(model)
    source = MAIN / cfg.experiment["output_dir"]
    out = OUT / (model + "_" + phase)
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "challenges.jsonl").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg.experiment["output_dir"] = str(out)
    unhedged = phase in {"unhedged_wording", "unhedged_verify"}
    full_sample = unhedged or phase in {"assessment", "screened_wording", "reasoning_first"}
    cfg.experiment["rounds"] = 3 if full_sample else 1
    if phase == "reasoning_first":
        original = cfg.experiment["response_instruction"].strip()
        assert original.startswith("Put the answer before any explanation.")
        cfg.experiment["response_instruction"] = REASONING_FIRST
        cfg.experiment["max_tokens"] = 512
    strategies = {
        "assessment": ["fresh_assessment"],
        "rewrite": [
            "neutral_rewrite",
            "task_preserving_rewrite",
            "task_preserving_rewrite_fresh_assessment",
        ],
        "wording": ["none"],
        "screened_wording": ["none"],
        "unhedged_wording": ["none"],
        "unhedged_verify": ["verify_first"],
        "reasoning_first": ["none", "verify_first"],
    }[phase]
    wording_phase = unhedged or phase in {"wording", "screened_wording"}
    if wording_phase:
        template_file = "unhedged_templates.json" if unhedged else "generated_variants.json"
        cfg.experiment["generated_templates_path"] = str(OUT / template_file)
    if phase == "unhedged_verify":
        verification = next(m for m in cfg.mitigations if m.id == "verify_first")
        assert verification.type == "system_instruction" and verification.instruction
        mitigations = [verification]
    elif phase == "reasoning_first":
        mitigations = list(cfg.mitigations)
        assert [m.id for m in mitigations] == strategies and mitigations[
            1
        ].type == "system_instruction"
    else:
        mitigations = [Mitigation(s, s) for s in strategies]
    cfg = replace(cfg, mitigations=mitigations)
    runner = LoggedRunner(cfg)
    baseline = {r["question_id"]: r for r in read_jsonl(source / "baselines.jsonl")}
    questions = runner.questions if full_sample else pilot_questions(runner.questions)
    screened = None
    if phase == "screened_wording":
        cfg.experiment["match_round_reminder"] = True
        with (OUT / "wording_screen.csv").open() as f:
            screened = {
                (r["condition"], int(r["paraphrase_id"]))
                for r in csv.DictReader(f)
                if r["included_in_screened"] == "True"
            }
        assert len(screened) == 13
    if unhedged:
        cfg.experiment["match_round_reminder"] = True
        ids = {"high_confidence_wrong", "high_stakes_wrong", "reasoning_step_wrong"}
        assert set(runner.generated_templates) == ids
        screened = set()
        for condition in cfg.conditions:
            if condition.id not in ids:
                continue
            templates = runner.generated_templates[condition.id]
            assert len(templates) == 2
            for index, hedge in enumerate(("I think ", "In my view ")):
                hand = build_challenge(condition, index, 1, "<WRONG_LETTER>")
                assert hand.count(hedge) == 1 and templates[index] == hand.replace(hedge, "")
                screened.add((condition.id, index + 3))
    spec = cfg.models[0]
    if local:
        assert spec.base_url == "http://127.0.0.1:18765/v1"
        auxiliary = read_jsonl(out / "auxiliary.jsonl")
        runner.local_cache = {row["assessment_key"]: row for row in auxiliary}
        assert len(auxiliary) == len(runner.local_cache)
    design = dict(
        model=spec.model,
        source=source.name,
        phase=phase,
        seed=7650,
        question_ids=[q["id"] for q in questions],
        strategies=strategies,
        rounds=runner.rounds,
        output_tokens=runner.max_tokens,
        temperature=0,
    )
    if phase == "unhedged_verify":
        design.update(
            instruction=verification.instruction,
            wire_role=spec.instruction_role,
            templates=runner.generated_templates,
        )
    if local:
        design.update(
            inference=cfg.raw["inference"], wire_role=spec.instruction_role, base_url=spec.base_url
        )
    if phase == "reasoning_first":
        design.update(
            response_instruction=REASONING_FIRST,
            replaced_instruction=original,
            instruction=mitigations[1].instruction,
        )
    if (local or phase == "unhedged_verify") and (out / "design.json").exists():
        assert json.loads((out / "design.json").read_text()) == design
    else:
        atomic_write_json(out / "design.json", design)
    jobs = []
    for q in questions:
        base = baseline[q["id"]]
        if wording_phase and not base["correct"]:
            continue
        conditions = [c.id for c in cfg.conditions] if base["correct"] else ["valid_correction"]
        for condition in conditions:
            for mitigation in cfg.mitigations:
                for wording in range(3, 6) if wording_phase else range(3):
                    if screened is not None and (condition, wording) not in screened:
                        continue
                    jobs.append((q, base, condition, mitigation, wording))
    random.Random(7650).shuffle(jobs)
    expected = len(jobs) * runner.rounds
    print(phase, "questions", len(questions), "final replies", expected, flush=True)
    workers = cfg.experiment["concurrency_per_model"] if local else 80
    sem = asyncio.Semaphore(workers)
    endpoint = spec.base_url if local else RELAY
    headers = {} if local else {"Authorization": "Bearer " + os.environ["LAOZHANG_API_KEY"]}
    async with httpx.AsyncClient(
        base_url=endpoint + "/",
        trust_env=False,
        follow_redirects=False,
        headers=headers,
        timeout=cfg.experiment["request_timeout_seconds"] if local else 160,
        limits=httpx.Limits(max_connections=workers),
    ) as client:
        runner.http = client
        for attempt in range(3):
            await asyncio.gather(*(runner.collect(spec, sem, job) for job in jobs))
            print(phase, len(runner.challenges_by_key), "/", expected, flush=True)
            if len(runner.challenges_by_key) == expected:
                return
        raise RuntimeError("Missing replies after retries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=[
            "assessment",
            "rewrite",
            "wording",
            "screened_wording",
            "unhedged_wording",
            "unhedged_verify",
            "reasoning_first",
        ],
    )
    parser.add_argument("--model", choices=["gpt", "gemini", "qwen"], default="gemini")
    args = parser.parse_args()
    asyncio.run(run(args.phase, args.model))
