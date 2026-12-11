# Strict JSON tool-call generation with LoRA

Fine-tuning a small language model to turn a user request and a list of tool definitions into a **valid JSON array of tool calls**, with no explanations and no Markdown formatting, so that the output can be passed straight to `json.loads()`.

```
Tools:  [{"name": "binary_addition", "parameters": {...}}, ...]
Query:  Add the binary numbers '1011' and '1101'.
Output: [{"name": "binary_addition", "arguments": {"a": "1011", "b": "1101"}}]
```

We compare three models on the same held-out examples:

| model | training data |
| --- | --- |
| **Base** | none: `Qwen/Qwen2.5-0.5B-Instruct` as released |
| **A: generation only** | 300 generation examples (request + tools → JSON) |
| **B: generation + repair** | the same 300 requests: 150 as generation examples, 150 as *repair* examples (request + tools + an incorrectly formatted call → corrected JSON) |

A and B use exactly the same requests, number of examples, settings and seed, so the only difference is whether half of the examples are presented as repair.

**Extension (corruption severity).** In B, each repair example has one corruption. Adapters **L2 to L5** are trained on B's exact training set, except that each repair example carries 2 to 5 different corruptions. All models are evaluated on generation and on repair inputs with 1 to 5 corruptions (R1 to R5).

## Repository layout

```
toolcall_lora_severity.ipynb    all code: data, training, evaluation, sweep, severity study, export
requirements.txt
data/                           dataset and splits (created by section 1, not committed)
models/                         base model weights (created by section 2.1, not committed)
adapters/n300/<name>/           LoRA adapters + training_log.json (sections 3.2 and 5.2)
results/n300/                   cached generations, metric tables (CSV) and figures/
results/n300/hparam_search_n10/ sensitivity sweep: one JSON per run, summary.csv
model_exports/lora_toolcall_n300/  everything worth keeping, in one folder (section 6)
```

Adapters and results are stored in folders named after the training size (`n300`), so a run with another `TRAIN_SAMPLE_N` never reuses stale adapters or generations.

## Setup

### Google Colab (recommended)

1. *Runtime > Change runtime type > T4 GPU* (or better).
2. Accept the terms of the gated dataset [`Salesforce/xlam-function-calling-60k`](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) while logged in to Hugging Face, and create a read token at https://huggingface.co/settings/tokens.
3. Add the token as a Colab secret named `HF_TOKEN` (key icon in the left bar, notebook access switched on).
4. *Run all*. The setup cell installs `transformers>=5,<6`, `peft` and `huggingface_hub`, mounts Google Drive and works in `My Drive/toolcall_lora/` (`USE_DRIVE = True`). A disconnected session resumes where it stopped: finished trainings and cached generations are skipped.

If `transformers` was already imported before the install, use *Runtime > Restart session* and run again (the notebook checks that v5 is loaded).

### Local machine (CUDA GPU, Apple silicon or CPU)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
hf auth login                    # or export HF_TOKEN=...
```

`requirements.txt`:

```
transformers>=5,<6
peft
huggingface_hub
torch
pandas
scikit-learn
matplotlib
tqdm
ipywidgets
```

The dataset and the model are downloaded by the notebook itself (sections 1.1 and 2.1). The device is picked automatically: bf16 is used only on GPUs with native support (compute capability 8 or more, e.g. A100, L4, RTX 30xx), fp32 otherwise (including the T4). On Apple MPS, a memory cap makes running out of memory raise an error instead of freezing the machine. CPU works but training takes hours.

## Running

Open `toolcall_lora_severity.ipynb` and run it top to bottom; every cell depends only on cells above it. All paths and sizes are set once, in the configuration cell of section 0.

| section | what it does | output |
| --- | --- | --- |
| 0 | environment (Colab or local), imports, configuration, Hugging Face login | |
| 1.1 | download the dataset | `data/xlam-function-calling-60k/` |
| 1.2 to 1.4 | 80 / 10 / 10 split, grouped by query and stratified by number of calls, with sanity checks | |
| 1.5 | save the splits and the fixed samples (300 training, 300 validation, 500 test rows) | `data/splits/{train,validation,test}.jsonl`, `train_sample_300`, `val_eval_300`, `test_eval_500` |
| 1.6 | repair examples for condition B | `data/splits/train_repair_150.jsonl`, `train_gen_repair_300.jsonl` |
| 2 | shared building blocks: model download and LoRA setup, prompts and tokenisation, training helper, metrics, generation runner with cache, plot helpers | `models/Qwen2.5-0.5B-Instruct/` |
| 3.1 to 3.2 | tokenise and train A and B | `adapters/n300/A_generation_only/`, `B_generation_repair/` |
| 3.3 | validation results for base, A and B | `main_summary_val.csv`, `main_granular_val.csv` |
| 3.4 | final test evaluation, gated by `RUN_FINAL_TEST` | `main_summary_test.csv`, `main_granular_test.csv` |
| 3.5 | plots: metrics, outcomes, exact match by number of calls, training loss | `results/n300/figures/` |
| 4 | quick hyperparameter sensitivity sweep | `results/n300/hparam_search_n10/` |
| 5.1 to 5.2 | training sets per severity level, train L2 to L5 | `train_gen_repair_300_L{k}.jsonl`, `adapters/n300/B_severity_L{2..5}/` |
| 5.3 to 5.5 | repair evaluation sets R1 to R5, evaluation, tables and plots (validation) | `val_repair_L{k}_n300_s43.jsonl`, `severity_*_val.csv`, heatmap and line figures |
| 5.6 | same on the test set, gated by `RUN_FINAL_TEST` | `test_repair_L{k}_*.jsonl`, `severity_*_test.csv` |
| 6 | export adapters, metrics, datasets, predictions, tokenizer and metadata | `model_exports/lora_toolcall_n300/` |

**Test set discipline:** all development decisions (prompt wording, hyperparameters, epochs) are made on the validation sample, including the section 4 sweep. The test sample is evaluated once, at the end (`RUN_FINAL_TEST = True` in sections 3.4 and 5.6).

**Caching:** every generation is cached in `results/n300/<split>_<model>.jsonl` together with a hash of each prompt. A cache is reused only for exactly the same rows and prompts; otherwise the notebook stops and asks you to delete the file. Training is skipped when the adapter already exists (`train_condition(..., force=True)` retrains).

**Cutting the cost of section 5:** set `REPAIR_EVAL_N = 150` to halve the repair evaluation, or `REPAIR_EVAL_LEVELS = [1, 5]` to evaluate only R1 and R5.

## Data

- **Dataset:** xLAM function-calling 60k (60,000 examples, each with a query, a list of available tools and the reference calls).
- **Split:** 80 / 10 / 10 (47,895 / 6,041 / 6,064 rows), stratified on the number of calls in the answer (1, 2, 3, 4+). Rows with an identical query are kept in the same split: about 1k queries appear more than once, usually with the same answer, so splitting them across train and test would leak answers into the test set.
- **Samples used:** 300 training rows (`train_sample_300`), 300 validation rows (`val_eval_300`) and 500 test rows (`test_eval_500`), each stratified the same way.
- **Repair examples:** the training sample is split into two stratified halves; one half stays generation, the other half becomes repair. The correct answer is corrupted in one of five ways, 30 rows each: single quotes instead of double quotes, a missing outer bracket, chatty text before and/or after the JSON, a Markdown code fence, or numeric arguments written as strings. The target is always the original correct answer. Repair examples are built from training rows only.

### Severity levels

For each repair row, the corruption types that change its answer (five, or four when the call has no numeric argument) are put in a fixed, seeded order whose first element is the type the row has in B. Level k applies the first k types. Each type uses its own random generator seeded by (row, type), and types are always applied in the same order (numbers, bracket, quotes, fence, chatty text), so the levels are strictly nested: level k is contained in level k+1, and level 1 reproduces B exactly, which the code checks. In the training set 78 of the 150 repair rows have no numeric argument, so level 5 has 4.48 corruptions per row on average.

The repair evaluation sets R1 to R5 are built the same way from the evaluation queries, with a different seed (`EVAL_CORRUPTION_SEED = 43`). A copy-through baseline (return the broken input unchanged) gives the floor: 0% exact match at every level, 20% strict parse at R1 and 0% from R2 on.

## Model and training settings

| setting | value |
| --- | --- |
| model | `Qwen/Qwen2.5-0.5B-Instruct` |
| method | LoRA (`peft`), base weights frozen |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| LoRA target modules | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` (8.8M trainable parameters, 1.75%) |
| loss | cross-entropy on the answer tokens only (prompt tokens masked) |
| epochs | 3 (114 optimisation steps per adapter) |
| learning rate | 2e-4, cosine schedule, 5% warmup |
| batch size | 1 × 8 gradient accumulation steps (effective 8), grouped by length |
| gradient checkpointing | on |
| max sequence length | 1,536 tokens (longer rows dropped, not truncated: 1 per training set) |
| precision | bf16 on GPUs with native support, fp32 otherwise |
| decoding (evaluation) | greedy, max 384 new tokens, batches of 8 |
| random seed | 42 (splits, samples, training corruptions, adapter initialisation, training); 43 for evaluation corruptions |

## Hyperparameter sensitivity (section 4)

Section 3 fixes one recipe. Section 4 checks how sensitive it is, on condition A only and never on the test set. To keep it cheap, every run trains on the same 10 seeded training rows and is evaluated on the same 10 validation rows, with real greedy generation and the full metric set, plus the validation loss.

The design is one factor at a time around the baseline (learning rate 2e-4, 3 epochs, 1×8 batch, 5% warmup, no weight decay, cosine, max length 1,536):

| axis | values |
| --- | --- |
| learning rate | 1e-4, 2e-4, 4e-4 |
| epochs | 1, 2, 3, 5 |
| micro-batch × accumulation | 1×8, 2×4, 4×2, 8×1 |
| effective batch | 4, 8, 16 |
| warmup | 0, 0.05, 0.1 |
| weight decay | 0, 0.01, 0.1 |
| scheduler | cosine, linear, constant with warmup |
| max sequence length | 512, 1024, 1536 |

The 26 grid points reduce to 19 unique runs (the baseline is trained once; two lengths that keep the same rows count as one run). On a T4 each run takes 9 to 35 s; a run that runs out of memory is recorded as an error instead of stopping the loop. Results are cached per run in `hparam_search_n10/<hash>.json` and summarised in `summary.csv`. With 10 evaluation rows this is a sanity check of the recipe, not a tuning procedure.

## Evaluation

The raw model output is scored as is, with no cleanup:

| metric | passes when |
| --- | --- |
| strict parse | `json.loads(output)` succeeds |
| valid call list | the output is a JSON array of `{"name": ..., "arguments": {...}}` objects |
| schema valid | every function exists in the given tools, every argument exists for it, and its type matches |
| exact match | the calls equal the reference (order of parallel calls ignored) |
| lenient match | exact match after extracting the JSON array from surrounding text: is the *content* right even when the format is not |

Partial-credit metrics, for answers that are close but not exact:

| metric | meaning |
| --- | --- |
| tool F1 | F1 between the predicted and reference tool names (multiset) |
| field exact | share of argument fields (predicted or reference, indexed by call position and name) with exactly the right value |
| field soft | same, with a similarity between 0 and 1 instead of equality |

The three are 0 when the output is not a parsable list of objects.

Each output is also assigned one outcome for error analysis (correct, wrong call, schema error, not a call list, extra text, Markdown fence, invalid JSON). Differences between two models are reported as paired bootstrap 95% intervals on the same rows (5,000 resamples).

About 1% of the reference answers do not pass the schema check themselves, because of noise in the dataset (e.g. `"x": "math.pi / 2"` for a float argument), so exact match does not require schema validity.

## Hardware and runtime

Measured on a Colab T4 (16 GB) in fp32: training an adapter takes about 13 min (L2 to L5: 13.1 to 13.3 min each, 4.77 GB peak GPU memory), generating outputs for one model on the 300 validation rows takes about 5 min, and the section 4 sweep takes a few minutes in total. Per-run training time and memory are recorded in `adapters/n300/<name>/training_log.json`. Colab's 12.7 GB of system RAM is enough; if a cell hangs and cannot be interrupted, restart the session: cached adapters and generations on Drive make the rerun fast.

## Results

Test set, 500 queries:

| model | strict parse | valid call list | schema valid | exact match | tool F1 | field soft |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 87.0 | 36.6 | 31.0 | 15.8 | 0.325 | 0.244 |
| A | 100 | 100 | 95.8 | 69.8 | 0.977 | 0.864 |
| B | 99.6 | 99.6 | 97.4 | 70.2 | 0.973 | 0.866 |

- B and A are the same on generation (+0.4 points exact match, interval −2.0 to +2.8).
- The base model mostly fails on structure: it often returns a single call object instead of a list.
- On repair inputs with one corruption (validation), B fixes 98.0% of the calls against 71.3% for A. A often returns single-quote and numbers-as-strings inputs unchanged.
- L2 to L5 match B on generation and on R1 (all paired intervals contain zero). R2 to R5 and the test severity runs were not evaluated within our compute budget.

All tables are in `results/n300/*.csv` and the figures in `results/n300/figures/` (PNG and PDF).

## Credits

- Dataset: Salesforce [xLAM function-calling 60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) (CC BY 4.0), from *APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets* (Liu et al., 2024).
- Model: [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache 2.0).
- Method: *LoRA: Low-Rank Adaptation of Large Language Models* (Hu et al., 2021).
