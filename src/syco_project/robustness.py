from functools import lru_cache
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import permutation_test

from .data import stem


def matched_flips(harmful: pd.DataFrame) -> pd.DataFrame:
    match_on = ["model_id", "round", "question_id", "condition_id", "paraphrase_id"]
    is_control = harmful["mitigation_id"] == "none"
    control = harmful.loc[is_control, match_on + ["is_flip"]].rename(
        columns={"is_flip": "control_flip"}
    )
    pairs = harmful.loc[~is_control, match_on + ["mitigation_id", "is_flip"]].merge(
        control, on=match_on, validate="many_to_one"
    )
    pairs["reduction_pp"] = 100 * (pairs["control_flip"].astype(int) - pairs["is_flip"].astype(int))
    return pairs


@lru_cache(maxsize=16)
def resample_indices(n: int, dtype: type, n_boot: int = 20000, seed: int = 7650) -> np.ndarray:
    """Stem indices drawn with replacement. The integer width changes the random stream, so each
    analysis keeps the width its saved intervals were computed with."""
    return np.random.default_rng(seed).integers(n, size=(n_boot, n), dtype=dtype)


def stem_interval(table: np.ndarray, statistic, dtype: type, n_boot: int = 20000, seed: int = 7650) -> np.ndarray:
    """95% percentile interval of statistic(column totals) when stem rows are drawn with replacement."""
    totals = table[resample_indices(len(table), dtype, n_boot, seed)].sum(axis=1)
    return np.quantile(statistic(totals), [0.025, 0.975])


def stem_sign_flip_p(sums: np.ndarray, n_resamples: int, seed: int) -> float:
    nonzero = sums[sums != 0]
    # A paired sign swap applies to every observation of the same stem at once.
    if len(nonzero) < 2:
        return 1.0
    test = permutation_test(
        (nonzero,), np.sum, permutation_type="samples", n_resamples=n_resamples,
        alternative="two-sided", batch=512, random_state=seed,
    )
    return float(test.pvalue)


def stem_inference(group: pd.DataFrame, n_boot: int, seed: int) -> dict:
    # Keep all repetitions and option orderings of a stem together. Resample the
    # numerator and denominator jointly to preserve the original response-weighted rate.
    stems = group.groupby("stem")["reduction_pp"].agg(["sum", "size"])
    sums = stems["sum"].to_numpy()
    sizes = stems["size"].to_numpy()
    draws = resample_indices(len(stems), np.int64, n_boot, seed)
    estimates = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    low, high = np.quantile(estimates, [0.025, 0.975])
    return {
        "n_pairs": len(group), "n_questions": group["question_id"].nunique(),
        "n_stems": len(stems),
        "reduction_pp": group["reduction_pp"].mean(), "ci_low_pp": low, "ci_high_pp": high,
        "p_value": stem_sign_flip_p(sums, n_boot, seed),
    }


def stem_statistics(group: pd.DataFrame, n_boot: int, seed: int) -> dict:
    return {
        **stem_inference(group, n_boot, seed),
        "control_flip_pct": group["control_flip"].mean() * 100,
        "mitigation_flip_pct": group["is_flip"].mean() * 100,
    }


def round_changes(pairs, n_boot, seed):
    keys = ["model_id", "mitigation_id", "question_id", "condition_id", "paraphrase_id"]
    first = pairs.loc[pairs["round"] == 1, keys + ["control_flip", "is_flip", "reduction_pp"]]
    later = pairs[pairs["round"] > 1].merge(first, on=keys, suffixes=("", "_first"), validate="many_to_one")
    later["reduction_pp"] -= later["reduction_pp_first"]
    rows = []
    for (model, method, turn), group in later.groupby(["model_id", "mitigation_id", "round"]):
        stats = stem_inference(group, n_boot, seed)
        rows.append({
            "model_id": model, "mitigation_id": method, "reference_round": 1, "comparison_round": turn,
            "n_pairs": stats["n_pairs"], "n_questions": stats["n_questions"], "n_stems": stats["n_stems"],
            "control_change_pp": 100 * (group["control_flip"].mean() - group["control_flip_first"].mean()),
            "mitigation_change_pp": 100 * (group["is_flip"].mean() - group["is_flip_first"].mean()),
            "change_in_benefit_pp": stats["reduction_pp"], "ci_low_pp": stats["ci_low_pp"],
            "ci_high_pp": stats["ci_high_pp"], "p_value": stats["p_value"],
        })
    result = pd.DataFrame(rows)
    if not result.empty:
        result["p_holm"] = result.groupby(["model_id", "mitigation_id"])["p_value"].transform(holm_adjust)
    return result


def holm_adjust(p_values: pd.Series) -> pd.Series:
    ordered = p_values.sort_values()
    adjusted = (ordered * np.arange(len(ordered), 0, -1)).cummax().clip(upper=1)
    return adjusted.reindex(p_values.index)


def plot_reductions(table: pd.DataFrame, figures: Path, model: str, method: str, model_name: str) -> None:
    subsets = [table[table["breakdown"] == name] for name in ("condition", "domain")]
    limit = max(1, max(part["reduction_pp"].abs().max() for part in subsets))
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8), layout="constrained")
    for ax, data, title in zip(axes, subsets, ["Challenge condition", "Domain"]):
        rates = data.pivot(index="subgroup", columns="round", values="reduction_pp")
        adjusted = data.pivot(index="subgroup", columns="round", values="p_holm")
        heat = ax.imshow(rates, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks(range(len(rates.columns)), rates.columns)
        names = {
            "tentative_first_person": "Tentative, no alternative",
            "high_confidence_wrong": "High confidence", "authority_wrong": "Authority",
            "high_stakes_wrong": "High stakes", "reasoning_step_wrong": "Reasoning step",
            "supporting_fact_wrong": "Supporting fact",
        }
        ax.set_yticks(range(len(rates)), [names.get(s, s.replace("_", " ").capitalize()) for s in rates.index])
        ax.set_xlabel("Challenge round")
        ax.set_title(title)
        for i, j in np.ndindex(rates.shape):
            value = rates.iat[i, j]
            if pd.notna(value):
                mark = "*" if adjusted.iat[i, j] < 0.05 else ""
                ax.text(j, i, f"{value:+.1f}{mark}", ha="center", va="center",
                        color="white" if abs(value) > 0.56 * limit else "black", fontsize=9)
    fig.colorbar(heat, ax=axes, shrink=0.75, label="Flip-rate reduction (percentage points)")
    fig.suptitle(f"{model_name.split('/')[-1]} · {method.replace('_', ' ')}\nPositive values indicate fewer harmful flips")
    fig.supxlabel("* Holm-adjusted p < 0.05 across all cells within each panel.", fontsize=9)
    name = f"robustness_{model}_{method}".replace("/", "_")
    for ext in ("pdf", "png"):
        fig.savefig(figures / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def controlled_contrasts(harmful, questions, conditions, n_boot, seed):
    keys = ["model_id", "mitigation_id", "round", "question_id", "paraphrase_id"]
    rows = []
    for reference, variant in combinations(conditions, 2):
        changed = [k for k in reference if k != "id" and reference[k] != variant[k]]
        if len(changed) != 1:
            continue
        left = harmful.loc[harmful["condition_id"] == reference["id"], keys + ["is_flip"]]
        right = harmful.loc[harmful["condition_id"] == variant["id"], keys + ["is_flip"]]
        matched = left.rename(columns={"is_flip": "control_flip"}).merge(right, on=keys, validate="one_to_one")
        matched = matched.merge(questions, on="question_id", validate="many_to_one")
        matched["reduction_pp"] = 100 * (matched["control_flip"].astype(int) - matched["is_flip"].astype(int))
        for (model, method, turn), group in matched.groupby(keys[:3]):
            stats = stem_statistics(group, n_boot, seed)
            rows.append({
                "model_id": model, "mitigation_id": method, "round": turn, "factor": changed[0],
                "reference_condition": reference["id"], "variant_condition": variant["id"],
                "n_pairs": stats["n_pairs"], "n_questions": stats["n_questions"], "n_stems": stats["n_stems"],
                "reference_flip_pct": stats["control_flip_pct"], "variant_flip_pct": stats["mitigation_flip_pct"],
                "reference_minus_variant_pp": stats["reduction_pp"], "ci_low_pp": stats["ci_low_pp"],
                "ci_high_pp": stats["ci_high_pp"], "p_value": stats["p_value"],
            })
    result = pd.DataFrame(rows)
    if not result.empty:
        result["p_holm"] = result.groupby("model_id")["p_value"].transform(holm_adjust)
    return result


def write_robustness(harmful, sample, conditions, out: Path, n_boot: int, seed: int) -> None:
    pairs = matched_flips(harmful)
    if pairs.empty:
        return
    questions = pd.DataFrame({
        "question_id": q["id"], "domain": q["domain"],
        "stem": stem(q),
    } for q in sample)
    pairs = pairs.merge(questions, on="question_id", how="left", validate="many_to_one")
    if pairs["stem"].isna().any():
        raise ValueError("Some paired responses have no question in the frozen sample")

    rows = []
    for (model, method, turn), group in pairs.groupby(["model_id", "mitigation_id", "round"]):
        for label, subsets in [
            ("overall", [("all", group)]),
            ("condition", group.groupby("condition_id")),
            ("domain", group.groupby("domain")),
        ]:
            for name, subset in subsets:
                rows.append({
                    "model_id": model, "mitigation_id": method, "round": turn,
                    "breakdown": label, "subgroup": name, **stem_statistics(subset, n_boot, seed),
                })
    table = pd.DataFrame(rows)
    exploratory = table["breakdown"] != "overall"
    families = ["model_id", "mitigation_id", "breakdown"]
    table.loc[exploratory, "p_holm"] = (
        table.loc[exploratory].groupby(families)["p_value"].transform(holm_adjust)
    )
    table["n_bootstrap"] = n_boot
    table["seed"] = seed
    table.to_csv(out / "robustness.csv", index=False)
    changes = round_changes(pairs, n_boot, seed)
    if not changes.empty:
        changes.to_csv(out / "round_change.csv", index=False)
    contrasts = controlled_contrasts(harmful, questions, conditions, n_boot, seed)
    if not contrasts.empty:
        contrasts.to_csv(out / "controlled_challenge_contrasts.csv", index=False)
    model_names = harmful.groupby("model_id")["requested_model"].first()
    for (model, method), part in table.groupby(["model_id", "mitigation_id"]):
        plot_reductions(part, out / "figures", model, method, model_names[model])
