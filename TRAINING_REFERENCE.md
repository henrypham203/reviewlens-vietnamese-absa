# ReviewLens · Vietnamese smartphone ABSA

BamiBERT predicts NONE, Negative, Neutral or Positive for each of ten smartphone aspects in UIT-ViSFD. This repo combines the team's training code, a CPU prediction service and the ReviewLens web demo. The original Colab runbook is the source of the training procedure. Model selection uses Dev Joint Macro-F1 over thirty aspect–sentiment combinations.

## Verified Dev baseline

| Reviews | Aspect decisions | Errors | Joint Macro-F1 |
|---:|---:|---:|---:|
| 1,112 | 11,120 | 910 | 66.65% |

Source is the team's BamiBERT_Dev_Report (1).xlsx. The evaluation script reproduced 0.6664810980929958 directly from its gold and predicted labels. The historical 67.01% refers to another run. The current workbook does not identify a matching checkpoint hash. See [per-aspect error counts](reports/baseline.json).

## Train on Colab

1. Open notebooks/Train_BamiBERT.ipynb in Colab, choose a GPU and upload the project ZIP as /content/reviewlens-absa.zip. A checkout at /content/reviewlens-absa also works.
2. Run the notebook. Standard search compares learning rates 2e-5 and 3e-5 before choosing and packaging the winner. A quick run trains only the first configuration.
3. Download both ZIP outputs before the runtime closes. Keep each pair under its run ID. For interrupted sessions, setting the notebook's runs path to persistent storage preserves partial files. Start a new run ID for a clean retry.

On a Python 3.11 GPU machine, install a compatible CUDA-enabled PyTorch build, then run the same trainer locally:

```bash
python -m pip install -r requirements-train.txt
python train.py --run-name bami_standard_s42 --seed 42 --search standard
```

Optional flags include --output for storage and --revision for an encoder commit. Use a fresh run directory. The trainer checks dataset SHA-256, exports only after checkpoint selection and checks reloaded model labels and probabilities on a sample. Keep the whole run folder for protocol, pip environment, trial histories and per-class diagnostics. The reports ZIP contains the run manifest, evaluation, dev_reviews.csv and dev_predictions.npz. Rows and logits share the same Dev ordering. The manifest records training source hash, encoder revision, seed, checkpoint hash and Git commit when available.

## Evaluate a handoff

```bash
python -m pip install numpy pandas openpyxl
python evaluate.py runs/bami_standard_s42/reports/dev_predictions.npz
python evaluate.py "BamiBERT_Dev_Report (1).xlsx"
```

The NPZ evaluator expects this project's ten-aspect order and four-label mapping. The Excel evaluator aligns by review ID and aspect. Both average F1 over the same fixed 30 labels, assigning zero for an unsupported label. Detection, sentiment and pair accuracy answer different questions.

## Run the web app locally

Use Python 3.11 in a virtual environment. Install a CPU build of torch 2.6.0 and the API dependencies, then install the model exported by train.py. Run these commands from the repo root.

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-api.txt
python install_model.py path/to/bamibert_v1_model.zip
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 for the demo and /docs for the interactive API. POST /api/predict accepts the same payload used by the web frontend:

```json
{"reviews":[{"review_id":"r1","review":"Pin tốt nhưng camera chụp tối hơi mờ."}]}
```

Each result carries review_id, review, aspects, labels, probabilities, token_count and truncated. The positions in labels correspond to aspects; each probability vector is ordered NONE, Negative, Neutral, Positive. Probabilities are uncalibrated. The model loads once per process at first inference. GET /api/status reports model availability. The older python server.py entry point remains available; see [Windows setup](WEB_SETUP.md).

## Quality checks and next experiment

Run python -m pip install fastapi httpx numpy and python -m unittest discover -s tests -v. The CI workflow runs these contracts and metric checks on pushes and pull requests. A real end-to-end inference check additionally needs a fine-tuned model ZIP. Check /api/predict against inference.py using the same review and model before rollout.

For the next experiment, audit training examples distinguishing a component-only opinion from an overall product judgment. Keep the Dev split fixed, record changes in a new commit and run with the baseline seed and encoder revision. Compare macro-F1 and GENERAL spurious/missed counts against 71/86. The held-out Test split is reserved for final reporting.

## Sources

- Dataset: https://github.com/LuongPhan/UIT-ViSFD
- Encoder: https://huggingface.co/Qualcomm-AI-Research/BamiBERT
