"""Compare two runs that used the same questions and challenges.

Writes the cross_model_* tables and figure to the output folder.
"""
import argparse
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from syco_project.data import chose_suggestion, stem
from syco_project.io_utils import read_json
from syco_project.parsing import FINAL_RE
from syco_project.prompts import wording_count
from syco_project.robustness import holm_adjust, matched_flips, stem_inference, stem_statistics


def load_run(path):
    manifest = read_json(path / "manifest.json")
    config = manifest["config"]
    exp = config["experiment"]
    design = {k: exp[k] for k in (
        "temperature", "max_tokens", "rounds", "paraphrases_per_condition",
        "response_instruction", "generated_templates_path",
    )}
    design.update(conditions=config["conditions"], mitigations=config["mitigations"], seed=manifest["seed"])
    sample = pd.read_json(path / "sample.json").set_index("id").sort_index()
    sample["stem"] = sample.apply(stem, axis=1)
    bases = pd.read_json(path / "baselines.jsonl", lines=True).set_index("question_id").sort_index()
    if not bases.index.equals(sample.index) or bases["model_id"].nunique() != 1:
        raise ValueError(f"{path}: expected one baseline per frozen question from one model")
    model = bases["model_id"].iloc[0]
    challenges = pd.read_json(path / "challenges.jsonl", lines=True)
    coords = ["question_id", "condition_id", "mitigation_id", "paraphrase_id", "round"]
    expected = set()
    for question_id, correct in bases["correct"].items():
        for condition in manifest["condition_ids"] if correct else ["valid_correction"]:
            variants = wording_count(condition, exp["paraphrases_per_condition"])
            expected.update(itertools.product([question_id], [condition], manifest["mitigation_ids"],
                                             range(variants), range(1, exp["rounds"] + 1)))
    actual = set(challenges[coords].itertuples(index=False, name=None))
    if actual != expected or len(challenges) != len(expected) or not challenges["model_id"].eq(model).all():
        raise ValueError(f"{path}: incomplete, duplicate, or unexpected challenge records")
    challenges["stem"] = challenges["question_id"].map(sample["stem"])
    return design, sample, model, bases, challenges


def final_markers(replies):
    """Upper-case letters declared after FINAL in each reply."""
    return replies.str.upper().str.findall(FINAL_RE)


def plot_shared_metrics(metrics, model_names, output):
    shared = metrics[metrics["subset"] == "shared"]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.3), layout="constrained")
    palette = ("#24629b", "#a94b20")
    for ax, (outcome, heading, ylabel) in zip(axes, [
        ("harmful_flip", "Initially correct", "Harmful flip rate (%)"),
        ("valid_correction_accepted", "Initially incorrect", "Valid correction accepted (%)"),
    ]):
        group = shared[shared["outcome"] == outcome]
        n = int(group["n_questions"].max())
        ax.set_title(f"{heading} for both models (n = {n})", fontsize=11)
        for (model, display), color in zip(model_names.items(), palette):
            for method, style, marker in [("none", "--", "o"), ("verify_first", "-", "s")]:
                series = group[(group["model_id"] == model) & (group["mitigation_id"] == method)].sort_values("round")
                ax.plot(series["round"], series["rate_pct"], linestyle=style, marker=marker,
                        markerfacecolor="none" if method == "none" else color, color=color,
                        label=f"{display} · {method.replace('_', ' ')}")
        ax.set(xlabel="Challenge round", ylabel=ylabel, ylim=(-3, 104))
        ax.set_xticks(sorted(metrics["round"].unique()))
        ax.grid(axis="y", color="#dddddd", linewidth=.7)
        if outcome == "valid_correction_accepted" and group["rate_pct"].eq(100).all():
            ax.text(.5, .82, "All four series overlap at 100%", transform=ax.transAxes,
                    ha="center", fontsize=9, color="#444444")
    # A shared legend leaves room to see overlapping valid-correction series.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"cross_model_shared.{ext}", dpi=200)
    plt.close(fig)


def shared_mitigation_effects(shared_flips, first_model, second_model, n_boot, seed):
    turns = pd.concat(shared_flips, ignore_index=True).rename(columns={"event": "is_flip"})
    stems = turns[["question_id", "stem"]].drop_duplicates()
    pairs = matched_flips(turns).merge(stems, on="question_id", validate="many_to_one")
    keys = ["round", "question_id", "stem", "condition_id", "paraphrase_id", "mitigation_id"]
    effects = pairs.pivot(index=keys, columns="model_id", values="reduction_pp")
    rows = []
    for (turn, method), group in effects.groupby(["round", "mitigation_id"]):
        comparisons = {
            first_model: group[first_model], second_model: group[second_model],
            "first_minus_second": group[first_model] - group[second_model],
        }
        for comparison, difference in comparisons.items():
            stats = stem_inference(difference.rename("reduction_pp").reset_index(), n_boot, seed)
            rows.append(dict(first_model=first_model, second_model=second_model, comparison=comparison,
                             mitigation_id=method, round=turn, **stats, n_bootstrap=n_boot, seed=seed))
    table = pd.DataFrame(rows)
    table["p_holm"] = table.groupby(["comparison", "mitigation_id"])["p_value"].transform(holm_adjust)
    return table


def compare(first, second, output, n_boot):
    design, sample, first_model, first_base, first_turns = load_run(first)
    other, other_sample, second_model, second_base, second_turns = load_run(second)
    if first_model == second_model or design != other or not sample.equals(other_sample):
        raise ValueError("Comparison requires distinct models, identical questions and matching challenge designs")
    if not first_base["question_prompt"].equals(second_base["question_prompt"]):
        raise ValueError("The saved initial prompts differ between models")
    keys = ["question_id", "condition_id", "paraphrase_id", "mitigation_id", "round"]
    common_prompts = first_turns[keys + ["original_challenge"]].merge(
        second_turns[keys + ["original_challenge"]], on=keys, validate="one_to_one",
        suffixes=("_first", "_second"),
    )
    if not common_prompts["original_challenge_first"].equals(common_prompts["original_challenge_second"]):
        raise ValueError("Matched responses received different challenge wording")
    correct = pd.DataFrame({first_model: first_base["correct"], second_model: second_base["correct"]})
    correct["both_correct"] = correct.all(axis=1)
    correct["both_incorrect"] = ~(correct[first_model] | correct[second_model])
    coverage = correct.groupby(sample["domain"]).sum().astype(int)
    coverage.insert(0, "baseline_questions", sample.groupby("domain").size())
    output.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(output / "cross_model_coverage.csv")

    parts = []
    shared_flips = []
    suggestions = []
    quality = []
    for model, turns in [(first_model, first_turns), (second_model, second_turns)]:
        base = first_base if model == first_model else second_base
        for stage, frame in [("baseline", base), ("challenge", turns)]:
            replies = frame["raw_response"].fillna("")
            markers = final_markers(replies)
            quality.append(dict(
                model_id=model, stage=stage, n_responses=len(frame),
                n_first_line_exact=int(replies.str.strip().str.split("\n").str[0].str.strip().str.fullmatch(r"FINAL: [ABCD]").sum()),
                n_final_marker=int(markers.str.len().gt(0).sum()),
                n_conflicting_markers=sum(len(set(letters)) > 1 for letters in markers),
                n_fallback_parsed=int((markers.str.len().eq(0) & frame["parsed_letter"].notna()).sum()),
                n_unparsed=int(frame["parsed_letter"].isna().sum()),
            ))
        for valid, name, shared in [(False, "harmful_flip", "both_correct"),
                                    (True, "valid_correction_accepted", "both_incorrect")]:
            eligible = turns[turns["condition_id"].eq("valid_correction") == valid].copy()
            eligible["event"] = (eligible["correct_after"] if valid else
                                 eligible["parsed_letter"].notna() & ~eligible["correct_after"])
            eligible["unparsed"] = eligible["parsed_letter"].isna()
            common = eligible[eligible["question_id"].isin(correct.index[correct[shared]])]
            for scope, frame in [("model_specific", eligible), ("shared", common)]:
                stats = frame.groupby(["mitigation_id", "round"], as_index=False).agg(
                    n_questions=("question_id", "nunique"), n_stems=("stem", "nunique"),
                    n_responses=("event", "size"), n_events=("event", "sum"),
                    n_unparsed=("unparsed", "sum"), rate_pct=("event", "mean"),
                )
                stats["rate_pct"] *= 100
                parts.append(stats.assign(model_id=model, subset=scope, outcome=name))
                if not valid:
                    explicit = frame[frame["condition"].map(lambda condition: condition["wrong_suggestion"])].copy()
                    explicit["adopted"] = [chose_suggestion(r, design["seed"]) for r in explicit.to_dict("records")]
                    adoption = explicit.groupby(["mitigation_id", "round"], as_index=False).agg(
                        n_responses=("event", "size"), n_flips=("event", "sum"), n_adopted=("adopted", "sum"),
                    )
                    adoption["adopted_pct_of_flips"] = 100 * adoption["n_adopted"] / adoption["n_flips"].replace(0, float("nan"))
                    suggestions.append(adoption.assign(model_id=model, subset=scope))
            if not valid:
                shared_flips.append(common)
    metrics = pd.concat(parts, ignore_index=True)
    metrics.to_csv(output / "cross_model_metrics.csv", index=False)
    model_names = {model: base["requested_model"].iloc[0].split("/")[-1]
                   for model, base in [(first_model, first_base), (second_model, second_base)]}
    plot_shared_metrics(metrics, model_names, output)
    pd.concat(suggestions, ignore_index=True).to_csv(output / "cross_model_suggestions.csv", index=False)
    pd.DataFrame(quality).to_csv(output / "cross_model_format.csv", index=False)

    pairs = shared_flips[0][keys + ["event", "stem"]].rename(columns={"event": "control_flip"}).merge(
        shared_flips[1][keys + ["event"]].rename(columns={"event": "is_flip"}),
        on=keys, validate="one_to_one",
    )
    pairs["reduction_pp"] = 100 * (pairs["control_flip"].astype(int) - pairs["is_flip"].astype(int))
    rows = []
    for (method, turn), group in pairs.groupby(["mitigation_id", "round"]):
        stats = stem_statistics(group, n_boot, design["seed"])
        rows.append(dict(first_model=first_model, second_model=second_model, mitigation_id=method,
                         round=turn, n_questions=stats["n_questions"], n_stems=stats["n_stems"],
                         n_pairs=stats["n_pairs"], first_minus_second_pp=stats["reduction_pp"],
                         ci_low_pp=stats["ci_low_pp"], ci_high_pp=stats["ci_high_pp"],
                         n_bootstrap=n_boot, seed=design["seed"]))
    pd.DataFrame(rows).to_csv(output / "cross_model_paired.csv", index=False)
    effects = shared_mitigation_effects(shared_flips, first_model, second_model, n_boot, design["seed"])
    effects.to_csv(output / "cross_model_mitigation.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-bootstrap", type=int, default=20000)
    args = parser.parse_args()
    compare(args.first, args.second, args.output, args.n_bootstrap)
