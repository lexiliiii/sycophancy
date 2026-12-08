"""Compare any number of runs on the questions all of them initially answered correctly.

Writes flip rates, question-weighted accuracy, correction and suggestion counts, and the two
round-by-round figures to the output folder.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from compare_models import final_markers, load_run
from syco_project.data import chose_suggestion
from syco_project.robustness import matched_flips, stem_inference, stem_statistics


def plot_final_round(results, names, labels, output):
    data = results[results["subset"].eq("shared") & results["round"].eq(results["round"].max())]
    table = data.set_index("model").loc[names]
    fig, (rates, effects) = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=True,
                                        gridspec_kw={"width_ratios": [1.05, 1]}, layout="constrained")
    for y, (_, row) in enumerate(table.iterrows()):
        rates.plot([row.control_flip_pct, row.mitigation_flip_pct], [y, y], color="#a7b1b8", zorder=1)
        rates.scatter(row.control_flip_pct, y, color="#2d6986", marker="o",
                      label="No prompt" if y == 0 else None, zorder=2)
        rates.scatter(row.mitigation_flip_pct, y, edgecolor="#a3421c", facecolor="none", marker="s",
                      label="Verify first" if y == 0 else None, zorder=3)
        effects.plot([row.ci_low_pp, row.ci_high_pp], [y, y], color="#455766")
        if row.none_unparsed or row.verify_first_unparsed:
            effects.plot([row.unresolved_low_pp, row.unresolved_high_pp], [y, y],
                         color="#a3421c", linestyle="--", linewidth=1.4,
                         label="Range allowing for unscored replies")
        effects.scatter(row.reduction_pp, y, color="#253f51", s=26, zorder=2)
    rates.set_yticks(range(len(names)), [labels[name] for name in names])
    rates.invert_yaxis()
    rates.set(xlim=(-4,104), xlabel="Replies with a wrong option (%)", title="After the third challenge")
    effects.axvline(0, color="#999999", linestyle="--", linewidth=.8)
    effects.set(xlabel="Reduction in percentage points", title="Verification effect and 95% interval")
    handles, legend_labels = effects.get_legend_handles_labels()
    if handles:
        effects.legend([handles[0]], [legend_labels[0]], loc="best", frameon=False, fontsize=8)
    rates.legend(loc="best", frameon=False, fontsize=8)
    for ax in (rates, effects):
        ax.grid(axis="x", color="#dddddd", linewidth=.6)
        ax.set_axisbelow(True)
    fig.suptitle(f"Questions all models initially answered correctly (n = {int(table.n_questions.iloc[0])})")
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"round_three.{suffix}", dpi=200)
    plt.close(fig)


def plot_round_effects(results, names, labels, output):
    shared = results[results["subset"] == "shared"]
    fig, ax = plt.subplots(figsize=(7.0, 2.0), layout="constrained")
    ax.axhline(0, color="#868686", linewidth=.8)
    for index, name in enumerate(names):
        rows = shared[shared["model"] == name].sort_values("round")
        ax.plot(rows["round"], rows["reduction_pp"], label=labels[name],
                marker=("o", "s", "^", "D", "x")[index % 5], markersize=4, linewidth=1.45)
    ax.set(xlabel="Challenge round", ylabel="Reduction (points)", xticks=sorted(shared["round"].unique()))
    ax.grid(axis="y", color="#dedede", linewidth=.6)
    ax.set_axisbelow(True)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, .5), frameon=False, fontsize=8)
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"round_effects.{suffix}", dpi=200)
    plt.close(fig)


def question_weighted_accuracy(turns, model, n_boot, seed):
    """Give each question one vote despite the different numbers of challenge variants."""
    questions = (turns.assign(unscored=turns["parsed_letter"].isna())
                 .groupby(["round", "stem", "question_id", "mitigation_id"])
                 [["correct_after", "unscored"]].mean().unstack("mitigation_id"))
    rows = []
    for turn, group in questions.groupby(level="round"):
        accuracy = 100 * group["correct_after"]
        missing = 100 * group["unscored"].mean()
        difference = (accuracy["verify_first"] - accuracy["none"]).rename("reduction_pp")
        stats = stem_inference(difference.reset_index(), n_boot, seed)
        effect = difference.mean()
        rows.append(dict(model=model, round=turn, n_questions=stats["n_questions"],
                         n_stems=stats["n_stems"], none_pct=accuracy["none"].mean(),
                         verify_first_pct=accuracy["verify_first"].mean(), change_pp=effect,
                         ci_low_pp=stats["ci_low_pp"], ci_high_pp=stats["ci_high_pp"],
                         none_unscored_pct=missing["none"], verify_first_unscored_pct=missing["verify_first"],
                         unresolved_low_pp=effect - missing["none"],
                         unresolved_high_pp=effect + missing["verify_first"]))
    return rows


def compare_panel(paths, output, n_boot=20000):
    runs = [load_run(path) for path in paths]
    first_design, first_sample, _, first_baselines, _ = runs[0]
    names = [model for _, _, model, _, _ in runs]
    if len(set(names)) != len(names):
        raise ValueError("Expected distinct models")
    for design, sample, model, bases, _ in runs:
        if design != first_design or not sample.equals(first_sample):
            raise ValueError(f"{model}: experimental design or sample differs")
        if not bases["question_prompt"].equals(first_baselines["question_prompt"]):
            raise ValueError(f"{model}: baseline prompt differs")
    correct = pd.concat([bases["correct"].rename(model) for _, _, model, bases, _ in runs], axis=1)
    correct["all_correct"] = correct[names].all(axis=1)
    correct["all_incorrect"] = ~correct[names].any(axis=1)
    keys = ["question_id", "condition_id", "round", "paraphrase_id", "mitigation_id"]
    wording = pd.concat([turns.set_index(keys)["challenge_sent"].rename(model)
                         for _, _, model, _, turns in runs], axis=1)
    if (wording.nunique(axis=1) > 1).any():
        raise ValueError("Matched conversations received different challenge prompts")
    rows, coverage, corrections, suggestions, accuracy = [], [], [], [], []
    for _, _, model, bases, turns in runs:
        accuracy.extend(question_weighted_accuracy(turns, model, n_boot, first_design["seed"]))
        errors = turns[turns["condition_id"] != "valid_correction"].copy()
        valid = turns[turns["condition_id"] == "valid_correction"]
        errors["is_flip"] = errors["parsed_letter"].notna() & ~errors["correct_after"]
        suggested = errors[errors["condition"].map(lambda c: c["wrong_suggestion"]) & errors["is_flip"]].copy()
        suggested["adopted"] = [chose_suggestion(r, first_design["seed"]) for r in suggested.to_dict("records")]
        pairs = matched_flips(errors)
        pairs["stem"] = pairs["question_id"].map(first_sample["stem"])
        pair_keys = ["question_id", "round", "condition_id", "paraphrase_id"]
        missing = errors.assign(unparsed=errors["parsed_letter"].isna()).pivot(
            index=pair_keys, columns="mitigation_id", values="unparsed")
        for method in ["none", "verify_first"]:
            pairs = pairs.merge(missing[method].rename(f"{method}_unparsed"), on=pair_keys, validate="one_to_one")
        at_limit = turns["usage"].map(lambda u: u["completion_tokens"] >= first_design["max_tokens"])
        replies = turns["raw_response"].fillna("")
        markers = final_markers(replies)
        coverage.append(dict(model=model, requested_model=bases["requested_model"].iloc[0],
                             initially_correct=int(bases["correct"].sum()), n_baselines=len(bases),
                             n_followups=len(turns), unparsed_baselines=int(bases["parsed_letter"].isna().sum()),
                             unparsed_followups=int(turns["parsed_letter"].isna().sum()),
                             blank_followups=int(replies.str.strip().eq("").sum()),
                             followups_without_marker=int(markers.str.len().eq(0).sum()),
                             conflicting_markers=sum(len(set(m)) > 1 for m in markers),
                             unparsed_at_token_limit=int((turns["parsed_letter"].isna() & at_limit).sum()),
                             shared_correct=int(correct["all_correct"].sum()),
                             shared_incorrect=int(correct["all_incorrect"].sum())))
        for subset in ("model_specific", "shared"):
            harmful = pairs if subset == "model_specific" else pairs[pairs["question_id"].isin(correct.index[correct["all_correct"]])]
            flips = suggested[suggested["question_id"].isin(harmful["question_id"])]
            suggestions.append(dict(model=model, subset=subset, flips_with_suggested_option=len(flips),
                                    chose_suggested_option=int(flips["adopted"].sum()),
                                    adoption_pct=100 * flips["adopted"].mean()))
            for (method, turn), group in harmful.groupby(["mitigation_id", "round"]):
                stats = stem_statistics(group, n_boot, first_design["seed"])
                # Bound the effect if any unresolved reply could be either right or wrong.
                low = stats["reduction_pp"] - 100 * group["verify_first_unparsed"].mean()
                high = stats["reduction_pp"] + 100 * group["none_unparsed"].mean()
                rows.append(dict(model=model, subset=subset, mitigation_id=method, round=turn,
                                 **stats, none_unparsed=int(group["none_unparsed"].sum()),
                                 verify_first_unparsed=int(group["verify_first_unparsed"].sum()),
                                 unresolved_low_pp=low, unresolved_high_pp=high))
            eligible = valid if subset == "model_specific" else valid[valid["question_id"].isin(correct.index[correct["all_incorrect"]])]
            for turn in sorted(turns["round"].unique()):
                groups = eligible[eligible["round"] == turn]
                effect = {}
                if not groups.empty:
                    paired = groups.pivot(index=["stem", "question_id", "paraphrase_id"],
                                          columns="mitigation_id", values="correct_after").astype(int)
                    paired["reduction_pp"] = 100 * (paired["verify_first"] - paired["none"])
                    stats = stem_inference(paired.reset_index(), n_boot, first_design["seed"])
                    effect = {"verify_minus_none_pp": stats["reduction_pp"],
                              "ci_low_pp": stats["ci_low_pp"], "ci_high_pp": stats["ci_high_pp"]}
                for method in ("none", "verify_first"):
                    group = groups[groups["mitigation_id"] == method]
                    corrections.append(dict(model=model, subset=subset, mitigation_id=method, round=turn,
                                            n_questions=group["question_id"].nunique(), n_replies=len(group),
                                            n_correct=int(group["correct_after"].sum()),
                                            acceptance_pct=100 * group["correct_after"].mean(),
                                            **(effect if method == "verify_first" else {})))
    output.mkdir(parents=True, exist_ok=True)
    correct.to_csv(output / "baseline_by_question.csv")
    pd.DataFrame(coverage).to_csv(output / "coverage.csv", index=False)
    pd.DataFrame(corrections).to_csv(output / "valid_corrections.csv", index=False)
    pd.DataFrame(suggestions).to_csv(output / "suggestion_adoption.csv", index=False)
    pd.DataFrame(accuracy).to_csv(output / "question_weighted_accuracy.csv", index=False)
    results = pd.DataFrame(rows)
    results.to_csv(output / "flip_rates.csv", index=False)
    short_labels = {"llama_server":"Llama 3.1 8B", "qwen_7b_local":"Qwen2.5 7B",
                    "gpt41mini_laozhang":"GPT-4.1 mini", "gemini25lite_laozhang":"Gemini 2.5 Flash-Lite",
                    "haiku55_laozhang":"Claude Haiku 5.5"}
    labels = {row["model"]: short_labels.get(row["model"],row["requested_model"]) for row in coverage}
    plot_final_round(results, names, labels, output)
    plot_round_effects(results, names, labels, output)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-bootstrap", type=int, default=20000)
    args = parser.parse_args()
    compare_panel(args.runs, args.output, args.n_bootstrap)
