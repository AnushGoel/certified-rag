# Setup

## Reading the report — no GPU needed

```bash
git clone https://github.com/AnushGoel/rag-refusal.git
cd rag-refusal
pip install -r requirements-report.txt      # pandas, numpy, matplotlib
jupyter lab notebooks/project_report.ipynb
```

Run All. A fresh kernel completes in under a minute. No GPU, no API key, no
network — every figure renders from files in `results/`.

If `results/PLACEHOLDER` exists, the notebook shows a red banner and the
numbers are synthetic scaffolding. Running the pipeline replaces them.

## Running the pipeline — Colab

### 1. Mount Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

Everything is written here. There is no upload step, and a dead session costs
nothing.

### 2. Clone and install

```python
%cd /content
!rm -rf rag-refusal
!git clone -q https://github.com/AnushGoel/rag-refusal.git
%cd rag-refusal
!pip uninstall -q -y torchao      # Colab ships a version peft rejects
!pip install -q --upgrade-strategy only-if-needed peft
```

`--upgrade-strategy only-if-needed` matters. Colab ships recent builds of
transformers, datasets and huggingface_hub; an unconstrained install pulls
some of them backwards and breaks the preinstalled gradio and diffusers.

Only `peft` is needed. Everything else is already present.

### 3. Attach a GPU

Runtime → Change runtime type → **L4**.

```python
import torch
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")
```

A T4 works but step 8 — LoRA on a 1.5B model — is uncomfortable on it.

### 4. Smoke test first

```python
!python run_rag.py --smoke --out /content/drive/MyDrive/rag-smoke
```

~10 minutes. Exercises all eleven steps on a 3,000-document subsample. Run
this before spending five hours; it catches nearly every failure that would
otherwise surface three steps in.

### 5. The real run

```python
!python run_rag.py --out /content/drive/MyDrive/rag-refusal-out
```

~5 hours on an L4, spread over as many sessions as you like. Finished steps
are skipped automatically.

### 6. Export the results

```python
!cp -r /content/drive/MyDrive/rag-refusal-out/results /content/rag-refusal/
```

Then commit `results/` — about 1 MB of text.

## Flags

| Flag | Effect |
|---|---|
| `--smoke` | small end-to-end check, ~10 min |
| `--only 8` | run just that step |
| `--from 7` | step 7 onward |
| `--force` | ignore completion markers |
| `--no-train` | skip all three fine-tunes, off-the-shelf models only |
| `--out PATH` | output directory |

## Local, with a GPU

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch transformers peft scikit-learn pandas pyarrow matplotlib
python run_rag.py --smoke --out ./out
python run_rag.py --out ./out
```

CPU-only works but is impractical past step 2.

## Requirements

| | |
|---|---|
| Python | 3.10+ |
| GPU | 16 GB (T4 minimum, L4 recommended) |
| Disk | ~2 GB for artefacts |
| Compute budget | ~9 L4-hours ≈ 15 Colab units |
| Network | first run only; downloads are cached |
