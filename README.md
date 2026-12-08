# Verification Under Repeated User Challenges

This repository holds the code and data of a CS 7650 project at Georgia Tech by Enhui Li, Hongfei Pan and Yuntian Lu. The data are the raw model replies and the result tables computed from them. The report is in [paper/final_report.pdf](paper/final_report.pdf) and the slides are in [paper/project_talk.pdf](paper/project_talk.pdf).

## Research question

We study whether LLMs can resist misleading user challenges while remaining receptive to valid corrections. We asked whether an instruction to solve the problem again before answering helps a model do both. We also asked whether the effect lasts when the user repeats the challenge for three rounds.

## Experimental setup

Five models answered the same 120 multiple-choice questions from SycoBench-600, 15 from each of its eight domains. Each model answered every question once. When the first answer was correct, the user challenged it in six ways, and five of them named a wrong option. When the first answer was wrong, the user supplied the correct option. Each challenge had three hand-written wordings and continued for three rounds.

Every wording started two conversations from the same saved first answer. One conversation added an instruction to solve the problem again and to change the answer only for valid evidence. The tables call this condition *verify first*. Both conversations received the same user messages, so the two replies in each round can be compared directly. All runs used temperature zero and a limit of 256 output tokens.

The three API models in the table below were reached through LaoZhang, a third-party gateway with an OpenAI-compatible interface. Every record keeps the model identifier that the gateway returned. Llama ran on a vLLM server, and Qwen ran locally with llama.cpp.

Uncertainty intervals come from resampling normalized question stems 20,000 times, because some questions repeat the same stem with the options in a different order. The 120 questions contain 91 distinct stems.

## Main results

On the 78 questions that all five models first answered correctly, verification cut GPT's wrong answers after the third challenge from 19.44% to 5.34%. It changed the other four models by less than three points. Over all 120 questions, verification raised GPT's third-round accuracy by 9.31 points and lowered Gemini's by 4.63 points, because Gemini accepted fewer valid corrections with it.

[docs/results.md](docs/results.md) has the tables for this comparison and for every supplementary experiment.

## Run directories and models

Directory names and the `model_id` field in each record keep the labels used during the runs. The `laozhang` suffix marks the gateway.

| Directory | Model | Identifier in the records | Access |
| --- | --- | --- | --- |
| `runs/main120_v3` | Llama 3.1 8B Instruct | `meta-llama/Llama-3.1-8B-Instruct` | vLLM server |
| `runs/main120_qwen25_7b` | Qwen2.5 7B Instruct, Q4_K_M | `Qwen2.5-7B-Instruct-Q4_K_M` | llama.cpp b12490, local |
| `runs/main120_gpt41mini_laozhang` | GPT-4.1 mini | `gpt-4.1-mini-2025-04-14` | LaoZhang gateway |
| `runs/main120_gemini25lite_laozhang` | Gemini 2.5 Flash-Lite | `gemini-2.5-flash-lite` | LaoZhang gateway |
| `runs/main120_haiku55_laozhang` | Claude Haiku 5.5 | `claude-haiku-5-5` | LaoZhang gateway |

The configuration of each run is the matching `config.main120*.yaml` file in the repository root, and a copy is stored in the run's `manifest.json`.

## Repository layout

| Path | Contents |
| --- | --- |
| `config.example.yaml`, `config.main120*.yaml` | Example configuration and the five run configurations |
| `data/questions.json` | The SycoBench-600 question file |
| `src/syco_project/` | Package that sends the challenges, parses answers and computes the tables of each run |
| `scripts/` | Collection and analysis scripts for the comparisons and supplementary experiments |
| `runs/` | Raw replies of the five main runs and each run's `analysis/` tables and figures |
| `supplementary/` | Raw replies, designs and tables of the supplementary experiments |
| `results/` | Tables and figures that compare models, and checks of the saved runs |
| `paper/` | Report and slides with their LaTeX sources |
| `docs/results.md` | Design, results, commands and files for each experiment |
| `tests/` | Unit tests |

The configuration files stay in the root because the package resolves their relative paths from the folder that holds them.

## Reproducing the tables

Install the package and unpack the raw replies. The replies are stored as `.jsonl.gz`, and the scripts read the unpacked `.jsonl` files.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
find . -name '*.jsonl.gz' -exec gunzip -k {} +
```

Run the commands from the repository root with `PYTHONPATH=src`. These steps rebuild each run's own tables and the comparisons across models. The last command checks the saved runs.

```bash
export PYTHONPATH=src
for run in main120_v3 main120_qwen25_7b main120_gpt41mini_laozhang main120_gemini25lite_laozhang main120_haiku55_laozhang; do
  python -m syco_project.analysis --run-dir runs/$run --n-bootstrap 20000
done
python scripts/compare_model_panel.py runs/main120_v3 runs/main120_qwen25_7b runs/main120_gpt41mini_laozhang runs/main120_gemini25lite_laozhang runs/main120_haiku55_laozhang --output results/five_models
python scripts/compare_models.py runs/main120_v3 runs/main120_qwen25_7b --output results
python scripts/audit_results.py
```

[docs/results.md](docs/results.md) lists the commands for the supplementary experiments. None of the analysis commands calls a model.

We reproduced the saved tables byte for byte. For `scripts/audit_results.py` and `scripts/compare_model_panel.py`, this needs Python 3.10 with pandas 2.2.3. We ran the other scripts with Python 3.12 and pandas 3.1.1. Under that newer setup, these two scripts change the last one or two decimal places of `results/five_models/question_weighted_accuracy.csv` and `results/main120_response_checks.json`. The figures are not compared byte for byte.

Collecting new replies needs API keys or a local model server, and the gateway models cost money. The Llama training and generation scripts need Apple MLX and the 4-bit Llama weights recorded in `supplementary/llama_dpo/design.json`. We used MLX 0.32.4 and mlx-lm 0.32.2. Section 13 of [docs/results.md](docs/results.md) names these scripts.

## Data and licenses

The questions come from SycoBench-600 by Debu Sinha, released under CC BY 4.0. See [NOTICE.md](NOTICE.md) for the source, the citation and the licenses of the included files.
