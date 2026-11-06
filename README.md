<div align="center">

# MEDSYN: Benchmarking Multi-EviDence SYNthesis in Complex Clinical Cases for Multimodal Large Language Models

**ACL 2026 (Findings)**

[![ACL Anthology](https://img.shields.io/badge/ACL%202026-Findings-blue)](https://aclanthology.org/2026.findings-acl.1183/)
[![arXiv](https://img.shields.io/badge/arXiv-2602.21950-b31b1b.svg)](https://arxiv.org/abs/2602.21950)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-MEDSYN-yellow)](https://huggingface.co/datasets/Frank-xd/MEDSYN)
[![Code License](https://img.shields.io/badge/Code-Apache%202.0-green.svg)](LICENSE)
[![Data License](https://img.shields.io/badge/Data-CC%20BY--NC--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
[![Tests](https://github.com/jianing-lab/MEDSYN/actions/workflows/tests.yml/badge.svg)](https://github.com/jianing-lab/MEDSYN/actions/workflows/tests.yml)

Boqi Chen<sup>1,2,†</sup>, Xudong Liu<sup>3,†,*</sup>, Jiachuan Peng<sup>2,4</sup>, Marianne Frey-Marti<sup>5</sup>,
Kyle Lam<sup>6</sup>, Bang Zheng<sup>7</sup>, Lin Li<sup>4</sup>, Jianing Qiu<sup>2</sup>

<sup>1</sup>ETH Zurich, <sup>2</sup>MBZUAI, <sup>3</sup>Amazon, <sup>4</sup>University of Oxford, <sup>5</sup>University of Bern,
<sup>6</sup>Imperial College London, <sup>7</sup>Peking University<br>
<sup>†</sup>Equal contribution &nbsp; <sup>*</sup>Work done before joining Amazon

</div>

<p align="center">
  <img src="assets/teaser.png" width="460" alt="MEDSYN overview: clinicians generate a differential diagnosis from heterogeneous clinical evidence before synthesizing it into a final diagnosis; MLLMs show a much larger gap between the two than physicians.">
</p>

This repository contains the official code of **MEDSYN**, a multilingual, multimodal benchmark of highly
complex clinical cases with up to 7 distinct visual clinical evidence (CE) types per case. Mirroring the
clinical workflow, MEDSYN evaluates multimodal large language models (MLLMs) on **differential diagnosis
(DDx) generation** and **final diagnosis (FDx) selection**. The paper has been accepted at **ACL 2026** and
is published in *Findings of the Association for Computational Linguistics: ACL 2026*.

* 📄 **Paper:** [ACL Anthology](https://aclanthology.org/2026.findings-acl.1183/) · [arXiv:2602.21950](https://arxiv.org/abs/2602.21950)
* 🤗 **Benchmark:** [huggingface.co/datasets/Frank-xd/MEDSYN](https://huggingface.co/datasets/Frank-xd/MEDSYN)

## News

* 🎉 MEDSYN has been accepted at **ACL 2026** (Findings). The benchmark and the evaluation code are now public.

## Overview

While top MLLMs match or even outperform expert clinicians on DDx generation, all of them show a much
larger **DDx–FDx performance gap** than physicians do. This points to a failure to synthesize
heterogeneous clinical evidence. Our analyses attribute this failure mode to:

1. **Over-reliance on less discriminative textual CE**, such as the medical history. Removing it, or
   replacing it with random tokens, *improves* diagnostic accuracy and shifts attention towards the image
   tokens (Finding 1).
2. **A cross-modal CE utilization gap.** The same evidence is weighted differently when it is shown as an
   image than when it is given as text. We introduce **Evidence Sensitivity** to quantify this gap, show
   that a smaller gap correlates with higher accuracy, and use it to guide **test-time prompt refinement**
   and **targeted supervised fine-tuning** (Finding 2).

This repository implements every experiment of the paper:

| Paper | What | Code |
|---|---|---|
| §3, App. A | Benchmark construction (GPT-5 extraction, summarization, distractor generation) | [`medsyn/construction`](medsyn/construction) |
| §3.2, §4.1–4.2, Table 2 | DDx generation and FDx selection with 18 MLLMs | [`medsyn/run_eval.py`](medsyn/run_eval.py), [`medsyn/models.py`](medsyn/models.py) |
| §3.2, App. B.1 | GPT-5 judge and metrics (Tables 2, 8–11, Figs. 4, 10, 11) | [`medsyn/judge.py`](medsyn/judge.py), [`medsyn/metrics.py`](medsyn/metrics.py) |
| Table 3 | Visual CE given as expert-derived findings | `run_eval --evidence text` |
| §4.3 Finding 1, Table 4 | REMOVE-TEXT and RANDOM-TEXT | `run_eval --history {remove,random}` |
| §4.3 Finding 1, App. B.2, Figs. 5, 12 | Relative Attention per Token (RAPT) | [`medsyn/analysis/rapt.py`](medsyn/analysis/rapt.py) |
| §4.3 Finding 2, Eq. 1–2, Tables 5, 12, 13, Figs. 6, 13–15 | Evidence Sensitivity and NMSE | [`medsyn/analysis/sensitivity.py`](medsyn/analysis/sensitivity.py) |
| Table 6, App. B.3 | Test-time prompt refinement | `run_eval --prompt refined` |
| Table 7, App. D, Table 14 | Targeted SFT | [`sft/`](sft) |
| Table 9, App. B.4 | Open-ended FDx generation | `run_eval --task open_fdx` |
| App. C, Fig. 16 | Physician evaluation interface | [`medsyn/human_eval.py`](medsyn/human_eval.py) |

## The MEDSYN benchmark

MEDSYN contains **452 complex clinical cases**: 398 English cases from the *New England Journal of
Medicine* Case Records and 54 Chinese case reports from the *National Medical Journal of China*. Cases
combine textual CE (medical history and physical examination) with visual CE from diagnostic
investigations (laboratory tests, CT, MRI, X-ray, microscopy, clinical photographs, ultrasound,
electrophysiology, ...), paired with the expert-derived diagnostic findings from the original reports.
During inference, a given CE type is provided either as raw images or as text, never both.

| Benchmark | # Images | Multilingual | Avg. # images per case | Avg. # evidence types per case |
|---|---:|:---:|---:|---:|
| VQA-RAD | 204 | ✗ | 1 | 1 |
| VQA-Med | 500 | ✗ | 1 | 1 |
| SLAKE | 96 | ✓ | 1 | 1 |
| PMC-VQA | 29k | ✗ | 1 | 1 |
| OmniMedVQA | 118k | ✗ | 1 | 1 |
| GMAI-MMBench | 21k | ✗ | 1 | 1 |
| MedXpertQA MM | 2.8k | ✗ | 2.1 | 2.74 |
| **MEDSYN** | **3.6k** | **✓** | **8.42** | **3.97** |

<p align="center">
  <img src="assets/examples.png" width="900" alt="Example final diagnosis selection tasks in English and Chinese">
</p>

The benchmark is hosted on the Hugging Face Hub:

```python
from datasets import load_dataset

ds = load_dataset("Frank-xd/MEDSYN", split="test")        # all 452 cases
en = load_dataset("Frank-xd/MEDSYN", "en", split="test")  # 398 English cases ("zh": 54 Chinese cases)

case = en[0]
case["clinical_history"]                                   # textual CE
case["images"], case["evidence_types"], case["findings"]   # one figure per visual CE type, with its findings
case["options"], case["answer"]                            # FDx selection question
case["ddx_prompt"], case["fdx_prompt"]                     # user prompts of the two tasks
```

See the [dataset card](https://huggingface.co/datasets/Frank-xd/MEDSYN) for a description of all fields.
Within this repository, `medsyn.data.load_cases("en" | "zh" | "all")` returns the cases as Python objects.
Since VLMEvalKit models read images from files, the images are written once as PNG files to
`~/.cache/medsyn/images` (set `MEDSYN_CACHE` to use another location).

## Installation

```bash
git clone https://github.com/jianing-lab/MEDSYN.git
cd MEDSYN
conda create -n medsyn python=3.10 -y && conda activate medsyn

pip install -e ".[eval]"                      # benchmark evaluation (VLMEvalKit) and analyses
pip install flash-attn --no-build-isolation   # used by the Qwen-VL models
pip install -e ".[sft]"                       # optional: targeted SFT (Appendix D, DeepSpeed)
```

* `pip install -e .` installs only the lightweight core (data loading, GPT-5 judge, metrics), and
  `pip install -e ".[dev]"` adds `pytest` for the unit tests in `tests/`.
* Models are run with [VLMEvalKit](https://github.com/open-compass/VLMEvalKit), pinned in `pyproject.toml`.
  DeepSeek-VL2 additionally needs the [`deepseek_vl2`](https://github.com/deepseek-ai/DeepSeek-VL2) package
  and Med-Mantis the [`mantis`](https://github.com/TIGER-AI-Lab/Mantis) package; both are best installed in
  a separate environment.
* Proprietary models and the GPT-5 judge read their API keys from the environment:
  `OPENAI_API_KEY` (GPT-o3, GPT-5.2, judge), `ANTHROPIC_API_KEY` (Claude Opus 4.5) and `GOOGLE_API_KEY`
  (Gemini 2.5 Pro / Flash).
* Open-weight models run on NVIDIA GPUs (the paper used 8× NVIDIA A6000; the 70B-scale models are split
  over several GPUs). The benchmark and its image cache take about 10 GB of disk.

## Quick start

Evaluate one model on both tasks, score its differential diagnoses with GPT-5, and print Table 2:

```bash
python -m medsyn.run_eval --model Qwen2.5-VL-7B --task fdx --subset en   # FDx selection
python -m medsyn.run_eval --model Qwen2.5-VL-7B --task ddx --subset en   # DDx generation
python -m medsyn.judge --task ddx --model Qwen2.5-VL-7B                  # GPT-5 judge (App. B.1)
python -m medsyn.metrics summary                                         # tables in outputs/tables/
```

Use `--subset zh` for the Chinese cases or `--subset all` for both, and `--dry-run` to print the exact
requests (system prompt, images and text) without loading a model. Responses are written to
`outputs/<task>/<setting>/<model>.jsonl`, and interrupted runs resume where they stopped.

### Evaluating your own model

Checkpoints of the supported model families, such as fine-tuned models, run like the models of Table 2;
`--model` sets the name of the output files:

```bash
python -m medsyn.run_eval --task fdx --subset all --model MyModel \
    --model-path <hub-id-or-local-dir> --model-family qwen2.5-vl   # or qwen3-vl, internvl, deepseek-vl2, mantis
```

For any other model, send the system prompt `medsyn.prompts.SYSTEM_PROMPTS[case["language"]][task]`
(`task` is `"ddx"` or `"fdx"`), then the images of `case["images"]` in order, then `case["ddx_prompt"]`
or `case["fdx_prompt"]`. Write one JSON line per case, `{"case_id", "language", "response"}` (FDx
records additionally `"correct": true/false`), to `outputs/<task>/image/<model>.jsonl`; the judge and
the metrics then work as for the built-in models.

## Reproducing the paper

The three scripts below run the complete set of experiments; the following sections show the individual
commands, in the order of the paper.

```bash
bash scripts/run_benchmark.sh   # Section 4.2: Table 2, Tables 8, 10, 11, Figure 4
bash scripts/run_ablations.sh   # Tables 3, 4, 6 and 9 (after run_benchmark.sh)
bash scripts/run_analysis.sh    # Evidence Sensitivity and RAPT (Tables 5, 12, 13; Figures 5, 6, 12-15)
```

### Main results (Section 4.2, Table 2)

```bash
bash scripts/run_benchmark.sh                     # all 18 models, both tasks, both languages
bash scripts/run_benchmark.sh GPT-5.2 Lingshu-7B  # or a selection of models
```

The script runs DDx generation and FDx selection, scores the DDx lists with the GPT-5 judge, and writes
Table 2 (DDx coverage rate and FDx accuracy), Table 8 and Figure 10 (DDx judge scores), and Tables 10–11
and Figure 4 (accuracy per clinical specialty) to `outputs/tables/`.

<details>
<summary><b>Evaluated models</b> (<code>--model</code>)</summary>

| `--model` | Model | VLMEvalKit backend |
|---|---|---|
| `Claude-Opus-4.5` | Claude Opus 4.5 (`claude-opus-4-5`) | Anthropic API |
| `GPT-o3` | GPT-o3 (`o3-2025-04-16`) | OpenAI API |
| `Gemini-2.5-Pro` | Gemini 2.5 Pro (`gemini-2.5-pro`) | Google API |
| `GPT-5.2` | GPT-5.2 (`gpt-5.2`) | OpenAI API |
| `Gemini-2.5-Flash` | Gemini 2.5 Flash (`gemini-2.5-flash`) | Google API |
| `InternVL3-78B` | [OpenGVLab/InternVL3-78B](https://huggingface.co/OpenGVLab/InternVL3-78B) | InternVLChat |
| `Qwen2.5-VL-72B` | [Qwen/Qwen2.5-VL-72B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-72B-Instruct) | Qwen2VLChat |
| `InternVL3.5-38B` | [OpenGVLab/InternVL3_5-38B](https://huggingface.co/OpenGVLab/InternVL3_5-38B) | InternVLChat |
| `Qwen3-VL-32B` | [Qwen/Qwen3-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct) | Qwen3VLChat |
| `DeepSeek-VL2` | [deepseek-ai/deepseek-vl2](https://huggingface.co/deepseek-ai/deepseek-vl2) (27B) | DeepSeekVL2 |
| `Qwen3-VL-8B` | [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | Qwen3VLChat |
| `InternVL3.5-8B` | [OpenGVLab/InternVL3_5-8B](https://huggingface.co/OpenGVLab/InternVL3_5-8B) | InternVLChat |
| `Med-Mantis` | [yangxk/Med-Mantis](https://huggingface.co/yangxk/Med-Mantis) | Mantis |
| `HuatuoGPT-Vision-7B` | [FreedomIntelligence/HuatuoGPT-Vision-7B-Qwen2.5VL](https://huggingface.co/FreedomIntelligence/HuatuoGPT-Vision-7B-Qwen2.5VL) | Qwen2VLChat |
| `Lingshu-7B` | [lingshu-medical-mllm/Lingshu-7B](https://huggingface.co/lingshu-medical-mllm/Lingshu-7B) | Qwen2VLChat |
| `Qwen2.5-VL-7B` | [Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | Qwen2VLChat |
| `DeepSeek-VL2-Tiny` | [deepseek-ai/deepseek-vl2-tiny](https://huggingface.co/deepseek-ai/deepseek-vl2-tiny) (3B) | DeepSeekVL2 |
| `Qwen3-VL-2B` | [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | Qwen3VLChat |

All models are evaluated zero-shot.
</details>

**Metrics.** Following Kanjee et al. (2023), GPT-5 grades each differential list against the final
diagnosis on a 0–5 scale; the **DDx coverage rate** is the percentage of cases with a score ≥ 4. **FDx
accuracy** is the percentage of correctly selected options.

| Model | EN DDx | EN FDx | ZH DDx | ZH FDx | Overall DDx | Overall FDx |
|---|---:|---:|---:|---:|---:|---:|
| Senior Physician | 77.13 | 72.11 | – | – | – | – |
| Claude Opus 4.5 | 84.92 | 64.57 | 61.11 | 55.56 | 82.08 | 63.49 |
| GPT-o3 | 86.15 | 64.07 | 64.81 | 48.15 | 83.60 | 62.17 |
| Gemini 2.5 Pro | 80.60 | 62.81 | 64.81 | 53.70 | 78.72 | 61.72 |
| GPT-5.2 | 88.55 | 60.45 | 66.04 | 55.56 | 85.86 | 59.87 |
| Gemini 2.5 Flash | 73.55 | 57.54 | 54.72 | 37.04 | 70.50 | 55.09 |
| InternVL3 (78B) | 66.25 | 44.72 | 38.89 | 31.48 | 61.63 | 43.14 |
| Qwen2.5-VL (72B) | 70.03 | 48.24 | 51.85 | 40.74 | 63.94 | 47.34 |
| InternVL3.5 (38B) | 64.23 | 43.47 | 37.74 | 24.07 | 53.53 | 41.15 |
| Qwen3-VL (32B) | 73.55 | 49.87 | 48.00 | 33.33 | 70.50 | 47.89 |
| DeepSeek-VL2 (27B) | 55.67 | 32.91 | 25.93 | 37.04 | 38.81 | 33.40 |
| Qwen3-VL (8B) | 62.47 | 40.20 | 39.22 | 31.48 | 66.08 | 39.16 |
| InternVL3.5 (8B) | 59.45 | 38.19 | 35.19 | 25.93 | 51.91 | 36.73 |
| Med-Mantis (8B) | 47.61 | 27.89 | 9.26 | 25.93 | 27.79 | 27.66 |
| HuatuoGPT-Vision (7B) | 60.71 | 38.69 | 24.07 | 31.48 | 49.01 | 37.83 |
| Lingshu (7B) | 58.44 | 36.93 | 22.22 | 33.33 | 49.90 | 36.50 |
| Qwen2.5-VL (7B) | 55.92 | 33.92 | 22.22 | 29.63 | 52.24 | 33.41 |
| DeepSeek-VL2 (3B) | 51.89 | 30.90 | 20.37 | 24.07 | 21.46 | 30.08 |
| Qwen3-VL (2B) | 52.14 | 30.90 | 20.37 | 25.93 | 34.82 | 30.31 |

### Visual CE as expert-derived findings (Table 3)

```bash
python -m medsyn.run_eval --model GPT-5.2 --task fdx --subset en --evidence text
```

### Results per clinical specialty (Figure 4, Tables 10–11)

FDx accuracy on the English subset per clinical specialty and specialty group, and the mean accuracy of
each model category across the eight specialty groups, computed from the FDx results of the main run:

```bash
python -m medsyn.metrics specialty
```

### Finding 1: text bias miscalibrates evidence weighting

**REMOVE-TEXT and RANDOM-TEXT (Table 4).** The textual CE is removed, or replaced by length-matched,
randomly sampled tokens:

```bash
python -m medsyn.run_eval --model Lingshu-7B --task fdx --subset en --history remove
python -m medsyn.run_eval --model Lingshu-7B --task fdx --subset en --history random
```

**Relative Attention per Token (Figures 5 and 12, Appendix B.2).** Layer-wise RAPT on the case text and on
the image tokens, with the clinical history and with RANDOM-TEXT:

```bash
python -m medsyn.analysis.rapt compute --model Lingshu-7B --history clinical
python -m medsyn.analysis.rapt compute --model Lingshu-7B --history random
python -m medsyn.analysis.rapt plot --model Lingshu-7B          # outputs/rapt/Lingshu-7B/rapt.png
```

RAPT reads the attention maps of every layer (eager attention); for the 7B models this takes about 40 GB
of GPU memory, which `device_map="auto"` spreads over the available GPUs.

### Finding 2: cross-modal misalignment distorts evidence calibration

**Evidence Sensitivity (Eq. 1–2, Tables 5 and 12, Figures 6, 13 and 14).** For every visual CE type
*e<sub>m</sub>* of a case, the sensitivity is the Jensen–Shannon divergence between the answer posteriors
with and without *e<sub>m</sub>*, measured with the visual CE given as images (*S*<sub>image</sub>) and as
text (*S*<sub>text</sub>). The cross-modal CE utilization gap is the NMSE relative to the diagonal
*S*<sub>image</sub> = *S*<sub>text</sub>:

```bash
python -m medsyn.analysis.sensitivity compute --model Lingshu-7B --evidence image
python -m medsyn.analysis.sensitivity compute --model Lingshu-7B --evidence text
python -m medsyn.analysis.sensitivity analyze --runs-dir outputs/sensitivity   # tables and figures in outputs/sensitivity/report/
```

**Test-time prompt refinement (Tables 6 and 13, Figure 15, Appendix B.3).** The system prompt directs
the model to the microscopy images:

```bash
python -m medsyn.run_eval --model Lingshu-7B --task fdx --subset en --prompt refined
python -m medsyn.analysis.sensitivity compute --model Lingshu-7B --evidence image --prompt refined
python -m medsyn.analysis.sensitivity analyze --runs-dir outputs/sensitivity --refined   # adds Table 13, Figure 15
```

**Targeted SFT (Table 7, Appendix D).** The utilization gap guides data curation: a microscopy-heavy
training set (1,500 QUILT-LLaVA + 1,500 PubMedVision samples) is compared with 3,000 general PubMedVision
samples, using full-parameter fine-tuning of Qwen2.5-VL (7B):

```bash
# 1. Download PubMedVision and QUILT-LLaVA Visual Instruct 107K (see sft/prepare_data.py), then:
python sft/prepare_data.py --recipe general \
    --pubmedvision-json PubMedVision/PubMedVision_InstructionTuning_VQA.json --pubmedvision-images PubMedVision \
    --output data/sft_general.json
python sft/prepare_data.py --recipe targeted \
    --pubmedvision-json PubMedVision/PubMedVision_InstructionTuning_VQA.json --pubmedvision-images PubMedVision \
    --quilt-json Quilt-LLaVA/quilt_instruct_107k.json --quilt-images Quilt-LLaVA/quilt_instruct \
    --output data/sft_targeted.json

# 2. Fine-tune on 8 GPUs (global batch 128, lr 5e-6, cosine schedule, 1 epoch, DeepSpeed ZeRO-2)
DATA=data/sft_general.json  bash sft/train.sh                                          # General SFT (Table 7)
DATA=data/sft_targeted.json bash sft/train.sh                                          # Targeted SFT (Table 7)
MODEL=lingshu-medical-mllm/Lingshu-7B DATA=data/sft_targeted.json bash sft/train.sh   # Table 14

# 3. Evaluate on FDx selection
python -m medsyn.run_eval --task fdx --subset en --model Qwen2.5-VL-7B-General-SFT \
    --model-path checkpoints/Qwen2.5-VL-7B-Instruct-sft_general --model-family qwen2.5-vl
python -m medsyn.run_eval --task fdx --subset en --model Qwen2.5-VL-7B-Targeted-SFT \
    --model-path checkpoints/Qwen2.5-VL-7B-Instruct-sft_targeted --model-family qwen2.5-vl
```

### Open-ended FDx generation (Table 9, Appendix B.4)

Models state their final diagnosis based on their own differential diagnosis, which is then graded by
GPT-5:

```bash
python -m medsyn.run_eval --model GPT-5.2 --task open_fdx --subset en   # requires the DDx run
python -m medsyn.judge --task open_fdx --model GPT-5.2
```

### Physician evaluation (Appendix C)

`medsyn.human_eval` builds the offline evaluation interface of Figure 16: a training phase with two
example cases, then for every case the clinical history and the diagnostic investigations, a free-text
differential diagnosis, a click-to-reveal final diagnosis question and an ambiguity flag. Responses are
saved automatically and exported as CSV:

```bash
python -m medsyn.human_eval build --subset en --output human_eval.html
python -m medsyn.human_eval score --responses responses.csv     # -> outputs/{fdx,ddx}/image/Physician.jsonl
python -m medsyn.judge --task ddx --model Physician             # GPT-5 judge of the physicians' DDx
python -m medsyn.metrics summary                                # "Senior Physician" row of Table 2
```

### Benchmark construction (Section 3, Appendix A)

`medsyn.construction` contains the GPT-5 prompts of Appendix A.2 and a pipeline that turns raw case
reports into benchmark cases: clinical information extraction, summarization of the expert
interpretations per CE type, differential diagnosis, distractor generation and assembly of the
multiple-choice questions. It reads one folder per case:

```
raw_cases/
└── <case_id>/
    ├── background.txt        # background and initial discussion of the report
    ├── caption.txt           # captions of the referenced figures and tables (optional)
    ├── final_diagnosis.txt   # ground-truth final diagnosis
    └── CT.png, ...           # one cropped image per visual CE type, named by the type
```

Each GPT-5 step writes one JSON file into every case folder; `assemble` collects the questions:

```bash
python -m medsyn.construction.pipeline extract raw_cases
python -m medsyn.construction.pipeline summarize raw_cases
python -m medsyn.construction.pipeline differential raw_cases --language en
python -m medsyn.construction.pipeline distractors raw_cases
python -m medsyn.construction.pipeline assemble raw_cases --output mcq.jsonl
```

## Repository structure

```
MEDSYN/
├── medsyn/
│   ├── constants.py         # models of Table 2, CE categories, clinical specialty groups
│   ├── data.py              # load the benchmark from the Hugging Face Hub
│   ├── prompts.py           # all task prompts (EN/ZH), RANDOM-TEXT, prompt refinement
│   ├── models.py            # the 18 MLLMs of Table 2 via VLMEvalKit
│   ├── run_eval.py          # DDx generation, FDx selection, open-ended FDx
│   ├── parsing.py           # answer extraction
│   ├── judge.py             # GPT-5 judge (Appendix B.1)
│   ├── metrics.py           # tables and figures
│   ├── analysis/            # Evidence Sensitivity and RAPT (Section 4.3)
│   ├── human_eval.py        # physician evaluation interface (Appendix C)
│   └── construction/        # benchmark construction (Section 3, Appendix A)
├── sft/                     # targeted supervised fine-tuning (Appendix D)
├── scripts/                 # end-to-end reproduction scripts
└── tests/                   # unit tests (pytest)
```

## Citation

If you find MEDSYN useful, please cite our paper:

```bibtex
@inproceedings{chen-etal-2026-medsyn,
    title = "{MEDSYN}: Benchmarking Multi-{E}vi{D}ence {SYN}thesis in Complex Clinical Cases for Multimodal Large Language Models",
    author = "Chen, Boqi  and
      Liu, Xudong  and
      Peng, Jiachuan  and
      Frey-Marti, Marianne  and
      Lam, Kyle  and
      Zheng, Bang  and
      Li, Lin  and
      Qiu, Jianing",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {ACL} 2026",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.findings-acl.1183/",
    doi = "10.18653/v1/2026.findings-acl.1183",
    pages = "23631--23655"
}
```

## License and intended use

The code is released under the [Apache 2.0 license](LICENSE). The MEDSYN benchmark is released under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for non-commercial research. The
copyright of the original case reports remains with their publishers. MEDSYN is intended for the
evaluation of AI models; it must not be used for clinical decision-making.

## Acknowledgements

This research was primarily supported by the ETH AI Center through an ETH AI Center doctoral fellowship
to Boqi Chen. We thank the developers of [VLMEvalKit](https://github.com/open-compass/VLMEvalKit),
[Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) and its fine-tuning code,
[PubMedVision](https://huggingface.co/datasets/FreedomIntelligence/PubMedVision) and
[QUILT-LLaVA](https://quilt-llava.github.io/), and the authors of the evaluated models.

## Contact

Please open an issue or contact Jianing Qiu (Jianing.Qiu@mbzuai.ac.ae).
