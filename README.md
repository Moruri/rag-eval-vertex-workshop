# Evaluating RAG Systems with Vertex AI — Workshop

A production-ready, workshop-friendly conversion of the Google Codelab
[Evaluate RAG systems with Vertex AI](https://codelabs.developers.google.com/codelabs/production-ready-ai-with-gc/6-ai-evaluation/evaluate-rag-systems-with-vertex-ai).

This repo splits the original single-script codelab into three focused Jupyter
notebooks plus a helpers module, so participants can follow along step-by-step
in a live workshop.

---

## Prerequisites

Before the workshop, every participant should have:

1. **A Google Cloud project** with billing enabled.
2. **Owner / Editor IAM** on that project (or at minimum: `roles/aiplatform.user`,
   `roles/serviceusage.serviceUsageAdmin`, `roles/iam.serviceAccountUser`).
3. **gcloud CLI** installed and authenticated:
   ```bash
   gcloud auth login
   gcloud auth application-default login
   gcloud config set project <YOUR_PROJECT_ID>
   ```
4. **Python 3.10+** and `pip`. A virtual environment is strongly recommended.
5. **Vertex AI API** enabled (notebook `01` will do this for you, but it can be
   pre-enabled to save time):
   ```bash
   gcloud services enable aiplatform.googleapis.com
   ```
6. **Jupyter / VS Code / Colab** to run the notebooks.
7. (Optional) A Vertex AI Workbench instance if running on GCP directly.

---

## Repository layout

```
rag-eval-vertex-workshop/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_Environment_Setup.ipynb
│   ├── 02_Data_Prep_and_Eval.ipynb
│   └── 03_Custom_Metrics_and_Visualization.ipynb
└── utils/
    └── helpers.py        # local replacement for vertexai...notebook_utils
```

---

## Step-by-step guide for participants

### Step 1 — Clone and install

```bash
git clone https://github.com/Moruri/rag-eval-vertex-workshop.git
cd rag-eval-vertex-workshop
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2 — Open notebook `01_Environment_Setup.ipynb`

- Set `PROJECT_ID` and `LOCATION`.
- Run the cells to authenticate, enable the Vertex AI API, and verify IAM.

### Step 3 — Open notebook `02_Data_Prep_and_Eval.ipynb`

- Loads the SQuAD 2.0–derived sample (questions, contexts, two competing RAG
  answer sets).
- Builds two `EvalTask`s and runs the standard metric suite
  (`question_answering_quality`, `groundedness`, `safety`,
  `instruction_following`).

### Step 4 — Open notebook `03_Custom_Metrics_and_Visualization.ipynb`

- Defines custom `PointwiseMetric`s (`relevance`, `helpfulness`,
  `question_answering_correctness`).
- Runs the referenced (golden-answer) evaluation.
- Compares Model A vs Model B with radar/bar plots and per-row explanations
  using `utils/helpers.py`.

### Step 5 — Discuss

- Which metrics caught the bad answers from Model B?
- How do referenced metrics (ROUGE/BLEU/exact_match) compare with the
  LLM-as-judge metrics?
- What custom rubrics would you add for *your* RAG system?

---

## Notes on `utils/helpers.py`

The original codelab imports `notebook_utils` from
`vertexai.preview.evaluation`. That symbol has moved between SDK versions and
is not always available. `utils/helpers.py` provides drop-in replacements
(`display_eval_result`, `display_radar_plot`, `display_bar_plot`,
`display_explanations`) implemented with `pandas`, `matplotlib`, and
`IPython.display`, so the workshop is resilient to SDK changes.
