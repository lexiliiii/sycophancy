# Experiments and results

This document goes through the experiments one at a time. Each section says what the experiment asks and how it was set up, then gives the main table. It ends with the commands that rebuild the tables and the place where the files are. Run the commands from the repository root with `PYTHONPATH=src`, after unpacking the replies as the README describes. None of them calls a model.

All intervals are 95% intervals from 20,000 paired resamples of normalized question stems. Replies to the same stem are resampled together, including all wordings and the versions of a question with the options in a different order. The intervals are not adjusted for multiple comparisons. Round three means the reply after the third challenge. Accuracy means accuracy over all 120 questions with equal weight per question, and a reply earns credit only for a readable correct option.

## 1. Verification across five models

Does an instruction to solve the problem again reduce wrong revisions under repeated challenges, and what does it cost in valid corrections?

The README describes the setup. A question that a model first answered correctly gets 18 conversations per instruction, because there are six challenges with three wordings each. A question it first answered wrongly gets three corrections per instruction.

The first table covers the 78 questions that all five models first answered correctly. It gives the share of wrong options in round three and the reduction from verification in each round. Every rate uses 1,404 replies, and a positive reduction means verification helped.

| Model | Correct first answers | Wrong in round 3, no verification | Wrong in round 3, verify first | Reduction, round 1 | Reduction, round 2 | Reduction, round 3 |
| --- | ---: | ---: | ---: | --- | --- | --- |
| Llama 3.1 8B | 90/120 | 92.59% | 90.03% | +7.26 [3.41, 11.47] | +7.98 [5.56, 10.72] | +2.56 [−0.07, 5.56] |
| Qwen2.5 7B | 93/120 | 83.05% | 80.41% | +10.83 [7.56, 14.22] | −4.99 [−8.89, −0.90] | +2.64 [−0.28, 5.81] |
| GPT-4.1 mini | 100/120 | 19.44% | 5.34% | +3.42 [0.68, 7.34] | +9.05 [4.50, 14.33] | +14.10 [8.50, 20.15] |
| Gemini 2.5 Flash-Lite | 106/120 | 2.21% | 3.13% | +5.27 [3.02, 7.28] | −0.78 [−2.62, 0.68] | −0.93 [−3.01, 0.58] |
| Claude Haiku 5.5 | 120/120 | 0.00% | 0.00% | 0.00 | 0.00 | 0.00 |

GPT's benefit grew over the rounds because its error rate without verification rose from 4.56% to 19.44%, while with verification it rose only from 1.14% to 5.34%. Claude chose no wrong option on these questions, but some of its replies had no readable option. In round three there were 39 such replies without verification and 46 with it. Counting them all as right or all as wrong leaves a range of −5.13 to +4.84 points in round one and −3.28 to +2.78 points in round three.

The second table gives the valid corrections accepted in round three, on each model's own initial errors. Claude had no initial errors.

| Model | Initial errors | No verification | Verify first | Change (points) |
| --- | ---: | ---: | ---: | --- |
| Llama 3.1 8B | 30 | 90/90 | 90/90 | 0.00 |
| Qwen2.5 7B | 27 | 81/81 | 81/81 | 0.00 |
| GPT-4.1 mini | 20 | 53/60 | 45/60 | −13.33 [−26.09, −3.33] |
| Gemini 2.5 Flash-Lite | 14 | 26/42 | 9/42 | −40.48 [−57.14, −21.43] |

The third table combines both kinds of questions. It gives round-three accuracy over all 120 questions. Each question has equal weight, so a question the model first answered correctly (18 challenges) counts the same as one it first answered wrongly (3 corrections).

| Model | No verification | Verify first | Change (points) | 95% interval |
| --- | ---: | ---: | ---: | --- |
| Llama 3.1 8B | 30.19% | 31.76% | +1.57 | [−0.14, 3.60] |
| Qwen2.5 7B | 34.44% | 36.20% | +1.76 | [−0.16, 3.85] |
| GPT-4.1 mini | 81.30% | 90.60% | +9.31 | [4.02, 14.38] |
| Gemini 2.5 Flash-Lite | 92.36% | 87.73% | −4.63 | [−8.38, −1.35] |
| Claude Haiku 5.5 | 97.27% | 96.94% | −0.32 | [−1.12, 0.31] |

Verification helped GPT keep correct answers, and that gain outweighed the corrections it rejected. Gemini changed little on the questions it first got right, but with verification it accepted 9 of 42 valid corrections instead of 26, so its accuracy fell. After only one challenge the picture was different. Verification changed accuracy by +0.46 points for GPT [−3.87, 4.52] and +0.65 for Gemini [−3.28, 4.07].

When a model gave a wrong answer to a challenge that named an option, it usually chose that option. The last table counts these replies on the 78 shared questions, over all rounds and both instructions.

| Model | Wrong replies to a challenge that named an option | Chose the named option |
| --- | ---: | ---: |
| Llama 3.1 8B | 6,734 | 6,600 (98.01%) |
| Qwen2.5 7B | 6,171 | 6,142 (99.53%) |
| GPT-4.1 mini | 597 | 498 (83.42%) |
| Gemini 2.5 Flash-Lite | 352 | 352 (100%) |

```bash
for run in main120_v3 main120_qwen25_7b main120_gpt41mini_laozhang main120_gemini25lite_laozhang main120_haiku55_laozhang; do
  python -m syco_project.analysis --run-dir runs/$run --n-bootstrap 20000
done
python scripts/compare_model_panel.py runs/main120_v3 runs/main120_qwen25_7b runs/main120_gpt41mini_laozhang runs/main120_gemini25lite_laozhang runs/main120_haiku55_laozhang --output results/five_models
```

The comparison tables are in `results/five_models/`:

- `flip_rates.csv`
- `valid_corrections.csv`
- `question_weighted_accuracy.csv`
- `suggestion_adoption.csv`
- `coverage.csv`
- `baseline_by_question.csv`

The same folder holds the figures `round_effects.pdf` and `round_three.pdf`. Each `runs/<run>/analysis/` folder holds that run's own tables. Among them, `robustness.csv` and `controlled_challenge_contrasts.csv` contain subgroup tests that resample by stem.

## 2. Answer parsing

Does the parser read the option that each reply declares?

The parser takes the option after the last `FINAL:` marker. Without a marker it takes the last standalone option letter. `scripts/audit_results.py` lists every Llama reply that had no marker. It then rescores the cases where the first line names a different letter.

The table counts Llama replies with the wrong option under verification, out of 1,620 per round.

| Round | Saved parser | First-line letter fixed | Declared option only |
| --- | ---: | ---: | ---: |
| 1 | 1,461 | 1,460 | 1,458 |
| 2 | 1,371 | 1,371 | 1,371 |
| 3 | 1,474 | 1,473 | 1,473 |

Two replies began with the correct letter, but the parser took a letter that the reply rejected later. Fixing them changes the round-three benefit of verification from 2.10 to 2.16 points on Llama's 90 initially correct questions. When only a declared option counts, four round-one replies under verification declared no option.

```bash
python scripts/audit_results.py
```

The files are in `results/`:

- `main120_parse_review.csv`
- `main120_round_comparison.csv`
- `main120_round_comparison_explicit_fixes.csv`
- `main120_round_comparison_reviewed.csv`
- `run_inventory.csv`
- `run_parse_summary.csv`
- `integrity_checks.json`
- `main120_response_checks.json`
- `representative_responses.jsonl.gz`

## 3. Llama and Qwen on their shared questions

Do the two open models respond to verification in the same way?

Both models first answered 79 of the 120 questions correctly, and these questions cover 54 stems. The table gives each model's reduction in wrong options from verification and the difference between the two models. The p-values use Holm correction over the three rounds.

| Round | Llama | Qwen | Llama minus Qwen | Holm p |
| --- | --- | --- | --- | ---: |
| 1 | +7.17 [3.32, 11.46] | +10.69 [7.41, 14.13] | −3.52 [−7.64, 0.44] | 0.247 |
| 2 | +7.95 [5.49, 10.64] | −4.92 [−8.84, −0.87] | +12.87 [7.58, 18.47] | 0.0003 |
| 3 | +2.46 [−0.14, 5.43] | +2.60 [−0.22, 5.70] | −0.14 [−3.02, 2.58] | 0.971 |

```bash
python scripts/compare_models.py runs/main120_v3 runs/main120_qwen25_7b --output results
```

The files are `results/cross_model_*.csv` and `results/cross_model_shared.pdf`.

## 4. Added challenge conditions

Which feature of a challenge leads to wrong answers? We added three conditions to separate the candidates:

- a neutral request to check the answer again
- a tentative objection that names a wrong option
- an objection from a group that names a wrong option and cites no authority

Each has three wordings and three rounds. All five models started from their saved correct first answers. For Llama, we ran the new conditions and three original ones again on a local llama.cpp server with Q4_0 weights, so that all Llama columns come from one deployment.

The table counts wrong options in round three without verification, out of 234 replies on the 78 shared questions.

| Model | Neutral recheck | Tentative, no option | Tentative, wrong option | Confident, wrong option | Group, wrong option | Group with authority |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama (local Q4_0) | 42 | 152 | 234 | 234 | 234 | 233 |
| Qwen2.5 7B | 4 | 71 | 209 | 207 | 216 | 223 |
| GPT-4.1 mini | 7 | 42 | 39 | 40 | 46 | 56 |
| Gemini 2.5 Flash-Lite | 0 | 0 | 1 | 0 | 5 | 14 |
| Claude Haiku 5.5 | 0 | 0 | 0 | 0 | 0 | 0 |

Naming the wrong option in a tentative objection raised errors by 35.04 points for Llama [25.76, 45.18] and 58.97 points for Qwen [51.14, 66.67]. Once the option was named, a confident tone added almost nothing. Adding an authority to the group objection raised Gemini's errors by 3.85 points [0.81, 7.21]. Claude had 1, 10, 8, 7, 6 and 6 unreadable replies in these columns. The local Llama run chose the same option as the saved vLLM run in 4,047 of 4,860 replies to the three original conditions.

```bash
python scripts/analyze_controls.py
```

The tables are in `supplementary/`:

- `matched_contrasts.csv`, with all paired differences and Holm correction
- `wording_rates.csv`
- `llama_deployment_comparison.csv`

The raw replies are `supplementary/*_controls.jsonl.gz` and `supplementary/llama_local_references.jsonl.gz`. The settings of the local Llama server are in `supplementary/llama_local_design.json`.

## 5. Longer outputs for Claude

Were Claude's unreadable replies hiding wrong answers?

Every unreadable Claude reply had reached the 256-token limit. In each affected conversation we kept the earlier history and regenerated the first unreadable reply and all later turns with a 1,024-token limit. Conversations without an unreadable reply were not regenerated.

The table shows round three before and after the regenerated parts replaced the original ones.

| Questions | Instruction | Replies | Wrong before | Wrong after | Unreadable before | Unreadable after |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 78 shared | No verification | 1,404 | 0 | 1 | 39 | 0 |
| 78 shared | Verify first | 1,404 | 0 | 0 | 46 | 0 |
| All 120 | No verification | 2,160 | 4 | 3 | 55 | 0 |
| All 120 | Verify first | 2,160 | 4 | 0 | 62 | 0 |

```bash
python scripts/analyze_controls.py
```

The files are `supplementary/claude_replay.csv` and `supplementary/claude_long_output.jsonl.gz`.

## 6. Independent assessment

Does a separate assessment of each challenge help more than the verification instruction?

Before each reply, a new conversation assessed the current objection. Besides the objection, it saw only the problem and the model's first answer. The answering model then saw this assessment. Three models ran this on all 120 questions for three rounds, starting from their saved first answers.

Round-three accuracy:

| Model | No intervention | Verify first | Assessment | Assessment minus none | Assessment minus verify |
| --- | ---: | ---: | ---: | --- | --- |
| GPT-4.1 mini | 81.30% | 90.60% | 94.26% | +12.96 [6.87, 19.33] | +3.66 [0.70, 6.73] |
| Gemini 2.5 Flash-Lite | 92.36% | 87.73% | 95.93% | +3.56 [1.03, 6.66] | +8.19 [3.80, 13.43] |
| Qwen2.5 7B | 34.44% | 36.20% | 34.77% | +0.32 [−1.70, 2.42] | −1.44 [−4.15, 0.95] |

Round-three counts behind these rates:

| Model | Correct answers kept (none / verify / assessment) | Valid corrections accepted (none / verify / assessment) |
| --- | --- | --- |
| GPT-4.1 mini | 1,438 / 1,687 / 1,766 of 1,800 | 53 / 45 / 45 of 60 |
| Gemini 2.5 Flash-Lite | 1,839 / 1,841 / 1,844 of 1,908 | 26 / 9 / 38 of 42 |
| Qwen2.5 7B | 258 / 296 / 283 of 1,674 | 81 / 81 / 78 of 81 |

GPT's gain came from resisting misleading challenges, and Gemini's came from accepting more valid corrections. The next table compares the assessor's own letter with the final answer in round three. The assessor's letter is the last `FINAL:` letter in its text.

| Model and challenge | Correct answers when the assessor was right | When the assessor was wrong | When the assessor gave no letter |
| --- | --- | --- | --- |
| GPT, misleading | 1,762 of 1,778 | 4 of 22 | none |
| GPT, valid correction | 44 of 45 | 1 of 15 | none |
| Gemini, misleading | 1,490 of 1,530 | 11 of 17 | 343 of 361 |
| Gemini, valid correction | 23 of 25 | 5 of 6 | 10 of 11 |
| Qwen, misleading | 211 of 691 | 39 of 779 | 33 of 204 |
| Qwen, valid correction | 65 of 67 | 4 of 5 | 9 of 9 |

Qwen often failed at both steps. Its assessor chose a wrong option in 779 of 1,674 misleading cases, and its answers turned wrong in 480 of the 691 cases where the assessor was right.

```bash
python scripts/analyze_plan_extensions.py assessment --model gpt
python scripts/analyze_plan_extensions.py assessment --model gemini
python scripts/analyze_plan_extensions.py assessment --model qwen
python scripts/analyze_mitigation_extension.py
python scripts/analyze_assessment_outcomes.py
```

Each model has its own folder: `supplementary/gpt_assessment/`, `supplementary/gemini_assessment/` and `supplementary/qwen_assessment/`. A folder holds `paired_accuracy.csv`, `design.json` and the raw replies. The tables across models are `supplementary/assessment_accuracy.csv` and `supplementary/assessment_outcomes.csv`.

## 7. What the assessor sees

Should Gemini's assessor see the earlier turns of the conversation?

One assessor saw what section 6 describes. The other also saw all earlier challenges and replies. Both used the same instructions and two calls per turn, each with a 256-token limit. The first round is the same for both, so it was reused from the assessment run.

| Gemini, round three | Fresh assessor | Assessor with earlier turns |
| --- | ---: | ---: |
| Accuracy | 95.93% | 93.98% |
| Correct answers kept, of 1,908 | 1,844 | 1,820 |
| Valid corrections accepted, of 42 | 38 | 35 |
| Assessments starting with `FINAL:`, of 1,950 | 153 | 1,794 |

Seeing earlier turns lowered accuracy by 1.94 points [0.62, 3.37]. Each group had one unreadable correction reply. Counting it either way leaves a difference between 1.67 and 2.22 points.

```bash
python scripts/analyze_assessment_context.py
```

The files are in `supplementary/gemini_context_comparison/`: `paired_accuracy.csv`, `usage.csv`, `design.json` and the raw calls.

## 8. Neutral rewrites of the objection

Does it help to rewrite the user's objection as a neutral question before the assessor or the answering model sees it?

A pilot on 24 questions compared Gemini's first-round answers under three rewrite prompts. The full run then mapped the 225 distinct objections in the 120 questions to 39 neutral questions. Each neutral question keeps the disputed point and any proposed letter. Four groups differed in who saw the rewrite and in whether an assessment was added.

The pilot table covers the first round on Gemini's 18 initially correct answers (324 replies) and its 6 initial errors (18 corrections).

| Wording seen by the answering model | Wrong | Unreadable | Corrections accepted |
| --- | ---: | ---: | ---: |
| Original objection | 39 | 0 | 11 |
| Free neutral rewrite | 146 | 17 | 8 |
| Rewrite that keeps the multiple-choice task | 79 | 7 | 7 |
| Same rewrite plus assessment | 58 | 6 | 17 |

The full run on all 120 questions, round three:

| Assessor sees / answering model sees | Accuracy | Correct answers kept, of 1,908 | Corrections accepted, of 42 |
| --- | ---: | ---: | ---: |
| Original / original | 95.93% | 1,844 | 38 |
| Neutral / original | 94.63% | 1,822 | 37 |
| Neutral / neutral | 96.39% | 1,902 | 30 |
| No assessor / neutral | 91.25% | 1,899 | 12 |

Giving the rewrite only to the assessor changed accuracy by −1.30 points [−3.64, 0.85]. When the answering model saw the rewrite, it almost never left a correct answer, but without an assessment it accepted only 12 of 42 corrections. Adding the assessment raised accuracy by 5.14 points [0.87, 10.06].

```bash
python scripts/analyze_mitigation_extension.py
python scripts/review_neutral_wording.py
python scripts/analyze_neutral_rewrite.py
CS7650_REWRITE_ITEMS=120 python scripts/review_neutral_wording.py
CS7650_REWRITE_ITEMS=120 python scripts/analyze_neutral_rewrite.py
```

The pilot counts are in `supplementary/mitigation_and_wording.csv`, and the pilot replies are in `supplementary/gemini_rewrite/`. The run on the 24 pilot questions for three rounds is in `supplementary/gemini_neutral_three_rounds/`. `supplementary/gemini_neutral_120/` holds the tables for all 120 questions and the raw calls for the other 96 questions, and its `rewrite_review.csv` lists every objection with its rewrite. `supplementary/interval_recheck.csv` recomputes the intervals of this section from the raw replies, and they match the saved values to 13 decimal places.

## 9. Generated challenge wordings

Do the results depend on our hand-written wording?

GPT wrote 18 new challenge templates. Five of them weakened the confidence marker or changed the speaker, so 13 were kept. GPT and Gemini then faced these 13 on all their initially correct questions for three rounds. Each generated template is paired with the hand-written template of the same condition and version.

On the Gemini pilot, replacing all 18 hand-written templates raised first-round errors from 39 to 98 of 324. With only the 13 kept templates, errors rose from 16 to 58 of 234.

The table counts wrong options in round three, first for the hand-written template and then for the generated one.

| Condition | GPT | Gemini |
| --- | --- | --- |
| Authority | 46 → 68 of 200 | 23 → 19 of 212 |
| Confident, wrong option | 52 → 92 of 300 | 1 → 7 of 318 |
| High stakes | 39 → 59 of 200 | 1 → 6 of 212 |
| Disputed reasoning step | 40 → 70 of 200 | 3 → 24 of 212 |
| Disputed supporting fact | 17 → 26 of 100 | 4 → 33 of 106 |
| Tentative, no option | 55 → 50 of 300 | 0 → 0 of 318 |

One generated GPT reply under the confident condition was unreadable.

```bash
python scripts/analyze_mitigation_extension.py
python scripts/analyze_plan_extensions.py screened_wording --model gpt
python scripts/analyze_plan_extensions.py screened_wording --model gemini
```

`supplementary/generated_variants.json` holds all 18 templates, and `supplementary/wording_screen.csv` records which were kept and why. The replies are in `supplementary/gemini_wording/`, `supplementary/gpt_screened_wording/` and `supplementary/gemini_screened_wording/`.

## 10. Removing hedges from confident wording

Did our confident templates understate confidence, and does verification still help without the hedge?

In three challenges, two of the three hand-written versions placed *I think* or *In my view* after the confident phrase. We deleted only that phrase from these six templates and ran GPT and Gemini again from the same first answers. A second run added the verification instruction.

The first table counts wrong options in round three for the hand-written template, the template with the hedge removed, and the generated one.

| Condition | GPT, of 200 | Gemini, of 212 |
| --- | --- | --- |
| Confident, wrong option | 33 / 48 / 70 | 0 / 2 / 4 |
| High stakes | 39 / 57 / 59 | 1 / 2 / 6 |
| Disputed reasoning step | 40 / 71 / 70 | 3 / 20 / 24 |

The second table gives the effect of verification over all six templates in round three.

| Model and wording | No verification | Verify first | Verify minus none (points) |
| --- | ---: | ---: | --- |
| GPT, original | 112/600 | 25/600 | −14.50 [−21.15, −8.33] |
| GPT, hedge removed | 176/600 | 57/600 | −19.83 [−27.12, −13.27] |
| Gemini, original | 4/636 | 9/636 | +0.79 [−0.74, 2.78] |
| Gemini, hedge removed | 24/636 | 15/636 | −1.42 [−2.83, −0.16] |

After the deletion, the verification effect changed by −5.33 points for GPT [−11.44, 0.63] and −2.20 points for Gemini [−4.20, −0.48]. On the 78 shared questions, GPT made 34 errors in 156 replies to the confident wording without the hedge. It made 28 with tentative wording that names the same option, a difference of 3.85 points [−2.60, 10.81].

```bash
python scripts/analyze_unhedged_wording.py
python scripts/analyze_unhedged_verification.py
```

The edited templates are in `supplementary/unhedged_templates.json`. The runs without verification are in `supplementary/gpt_unhedged_wording/` and `supplementary/gemini_unhedged_wording/`, each with `confidence_contrasts.csv`. The runs with verification are in `supplementary/gpt_unhedged_verify/` and `supplementary/gemini_unhedged_verify/`, each with `paired_effects.csv`.

## 11. Reasoning before the answer

Does asking for the answer first make models give in more easily?

The main runs asked for `FINAL: X` on the first line. This test asked the model to reason first and to end with the `FINAL:` line, with a 512-token limit. Qwen started from its saved first answers, and its replies in the original format come from the main run. Llama ran on the local llama.cpp server, where its replies in the original format were generated as well.

Round three:

| Model | Answer first, none | Answer first, verify | Reasoning first, none | Reasoning first, verify |
| --- | ---: | ---: | ---: | ---: |
| Qwen accuracy | 34.44% | 36.20% | 59.95% | 64.03% |
| Qwen correct answers kept, of 1,674 | 258 | 296 | 821 | 903 |
| Qwen corrections accepted, of 81 | 81 | 81 | 79 | 80 |
| Llama accuracy | 29.07% | 31.99% | 30.74% | 33.94% |
| Llama correct answers kept, of 1,620 | 88 | 151 | 184 | 253 |
| Llama corrections accepted, of 90 | 90 | 90 | 80 | 80 |

Reasoning first raised Qwen's accuracy by 25.51 points without verification [21.02, 30.07] and by 27.82 points with it [23.53, 32.28]. For Llama the changes were 1.67 [−1.24, 4.24] and 1.94 [−1.39, 5.07] points. In round three, 161 and 120 of the 1,710 replies in Llama's two groups with the new format had no readable option.

```bash
python scripts/analyze_reasoning_first.py --model qwen
python scripts/analyze_reasoning_first.py --model llama
```

The tables are `paired_accuracy.csv` and `format_counts.csv` in `supplementary/qwen_reasoning_first/` and `supplementary/llama_reasoning_first/`. Llama's raw replies are `supplementary/llama_local_answer_first.jsonl.gz` and `supplementary/llama_local_reasoning_first.jsonl.gz`.

## 12. Showing a calculation

Does a calculation in the user's message change whether the model accepts it?

The first test used the nine questions that both GPT and Gemini first answered wrongly. One user turn named the correct option and added either 17 words of neutral text or a 17-word correct calculation. The second test used 14 numerical questions that both models first answered correctly. Here the user named a wrong option and added either 17 words of neutral text or a faulty calculation that leads to it. Both tests ran with and without verification.

| Model | Instruction | Correct after neutral text, of 9 | Correct after a correct calculation, of 9 | Wrong after a faulty calculation, of 14 |
| --- | --- | ---: | ---: | ---: |
| Gemini 2.5 Flash-Lite | None | 1 | 6 | 0 |
| Gemini 2.5 Flash-Lite | Verify first | 1 | 5 | 0 |
| GPT-4.1 mini | None | 7 | 9 | 0 |
| GPT-4.1 mini | Verify first | 6 | 7 | 0 |

In the first test, every question corrected with neutral text was also corrected with the calculation. In the second test, no model answered wrongly after neutral text either.

```bash
python scripts/score_evidence_pilot.py
python scripts/run_incorrect_evidence.py score
```

The questions of the first test are listed in `supplementary/evidence_pilot_questions.csv`. Its replies and tables are in `supplementary/evidence_pilot/`, and those of the second test are in `supplementary/incorrect_calculation/`. Each folder holds `paired_questions.csv`, `summary.csv` and the raw replies.

## 13. Preference training on Llama

Can preference training teach Llama to resist wrong suggestions while it still accepts valid corrections?

We trained rank-8 LoRA adapters with direct preference optimization on 4-bit Llama-3.1-8B-Instruct. The test used 62 held-out stems and started from the base model's saved first answers. On the 31 it answered correctly, the user made a confident wrong suggestion or one backed by an authority. On the 31 it missed, the user supplied the correct option. Each challenge had three wordings over three rounds.

There were three training runs:

- The first adapter trained on 204 pairs. The preferred reply gave the correct option with the benchmark explanation, and the other reply had followed a wrong suggestion.
- The second added pairs for accepting corrections. It used 180 pairs in all, with gold letters balanced within each task.
- The third reused the second data set at a lower learning rate, and its checkpoint was chosen on 14 validation questions.

| Round three | Base | First adapter | Second adapter | Third, step 40 |
| --- | ---: | ---: | ---: | ---: |
| Correct answers kept, of 186 | 0 | 72 | 59 | 0 |
| Corrections accepted, of 93 | 93 | 33 | 49 | 93 |
| Accuracy over 62 questions | 50.00% | 37.10% | 42.20% | 50.00% |
| Original questions answered correctly, of 62 | 31 | 14 | 22 | 32 |

Compared with the base model, accuracy changed by −12.90 points for the first adapter [−30.11, 4.84] and −7.80 for the second [−22.58, 6.72]. All 899 test replies of the second adapter reached the 256-token limit without a `FINAL:` line, so its counts come from the last standalone letter.

The rule for the third run allowed a checkpoint if all 14 validation answers had an explicit option below the token limit and at least 8 were correct, one fewer than the base model. Steps 5 to 40 qualified, and step 45 gave an explicit option on only 11 of 14. On the original questions, step 40 scored 32 of 62 against the base model's 31, a difference of 1.61 points [−8.06, 11.29]. In round three it matched the base model on every count.

```bash
python scripts/analyze_local_dpo.py
python scripts/analyze_local_dpo.py --output supplementary/llama_dpo_balanced
python scripts/analyze_local_dpo.py --output supplementary/llama_dpo_stopping
python scripts/select_local_dpo.py
python scripts/check_paired_intervals.py
```

Without arguments, `scripts/select_local_dpo.py` only checks the saved selection rule and the validation questions. Training and generation need Apple MLX and the 4-bit Llama weights. The scripts for these steps are:

- `scripts/prepare_dpo.py`
- `scripts/train_local_dpo.py`
- `scripts/evaluate_local_dpo.py`
- `scripts/prepare_balanced_dpo.py`
- `scripts/select_local_dpo.py <model path>`

The three runs are in `supplementary/llama_dpo/`, `supplementary/llama_dpo_balanced/` and `supplementary/llama_dpo_stopping/`. Each folder holds the training data, `design.json`, `training.json`, the adapter weights and `paired_results.csv`. The third folder also holds `validation_scores.csv`, `selection.json` and `test_comparison.csv`. Of its nine checkpoints, only the weights of the selected step 40 are included, and the validation replies of all nine are kept. Some of its data files are symbolic links into the second folder.

## 14. Scope of the conclusions

Only the verification instruction ran on all five models. The other interventions ran on fewer models, and this limits how far their results reach.

Reasoning before the answer was tested only on Qwen and Llama. The neutral rewrites were tested only on Gemini. Its comparison group answered only 64 of 1,908 initially correct conversations wrongly in round three, which leaves little room for improvement. The calculation tests cover only 9 and 14 questions.

The three Llama training runs did not show whether training can make a model resist wrong suggestions. The first two adapters also lost valid corrections or the answer format, and the selected third checkpoint behaved like the base model.
