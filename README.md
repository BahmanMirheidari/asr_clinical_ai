# Clinical ASR research API (draft)

A separate, local-first research prototype for importing ASR records and
visit-level assessment labels, evaluating transcript baselines, and serving
locally fitted model artifacts.

> **Research prototype only.** It does not diagnose, estimate clinical scores,
> or provide clinical advice. Do not put identifiable or real patient data into
> this prototype. SQLite is unencrypted and the API has no authentication; keep
> it on loopback and use synthetic/de-identified data only.

## Example input formats

`examples/outcomes.csv` follows the supplied research header: `research_ID`,
`pseudo_unq_id`, `dir_name`, `DIAG`, demographics, and the PHQ-9, GAD-7, and
MoCA columns. Each row represents one visit. `research_ID` is the participant
grouping key; `pseudo_unq_id` identifies that visit.

`examples/asr_json/` contains one ASR record per JSON file, named after the
audio (`SYN_D001_V01_Q1.json` through `SYN_D001_V01_Q3.json`). Q1 is a generic
picture description, Q2 is animal naming in one minute, and Q3 is P-word
fluency in one minute. Each visit's three files join to one CSV row through
`dir_name`. All IDs, labels, transcripts, audio paths, and scores are synthetic;
the `.wav` files are not included.

Example synthetic transcripts:

- Q1: `A person is standing beside a table. A small dog is looking at a ball.`
- Q2 (60 seconds): `dog, cat, horse, rabbit, ...`
- Q3 (60 seconds): `paper, picture, people, purple, ...`

MCI response lengths use overlapping ranges with HC; dementia responses are
generated shorter on average. This is a deliberately artificial data pattern,
not a description of how people with those diagnoses actually speak.

The generated example cohort has 52 participants and 94 visits: 10 dementia
(5 with 3 visits and 5 with 2), 20 MCI (10 with 3, 5 with 2, 5 with 1), and 22
HC (20 with 1, 2 with 2). This follows the later exact counts and therefore
does **not** represent “98% with no repeat visit”: 25 of the 52 participants
have one visit. There are 282 Q1-Q3 JSON files; 14 (about 5%) have an empty
transcript. MCI and HC responses are intentionally overlapping, while the
synthetic dementia responses are generally shorter. These artificial patterns
must not be treated as clinical evidence.

Across the 94 visits, the generator makes 75 PHQ-9 scores below 5 and 75 GAD-7
scores from 0 to 5; it includes scores up to 27 and 21 respectively. MoCA has
84 totals above 25 and 10 between 15 and 24. The generated MoCA subscores sum
to the total. Score distributions are synthetic and are not intended to
represent a real cohort; scores are generated independently of diagnosis and
transcript content, so they contain no designed predictive relationship.

Regenerate the deterministic CSV and per-question JSON examples with:

```bash
python examples/generate_synthetic_data.py
```

## Research CSV/TSV and ASR JSON

The importer also accepts the research format:

- `research_ID` maps to `participant_id`
- `pseudo_unq_id` maps to `visit_id`
- `dir_name` links the CSV row to ASR JSON whose `audio_file` starts with that
  directory name, for example `DIRNAME_Q1.wav`; the importer also derives this
  name from the audio filename when the JSON has no `dir_name` field
- `DIAG`, `PHQ-9`, `GAD-7`, age, gender, and MoCA columns are stored with the
  matching visit
- ASR JSON transcript, duration, word count, and word timestamps are stored on
  the response identified from `_Q<number>` in `audio_file`
- up to Q1-Q14 are accepted; empty transcript records are retained for coverage
  counts and excluded from text features
- blank cells and `X`/`XX` (case-insensitive) are treated as missing values;
  required participant/visit identifiers still cannot be missing

CSV and tab-separated TSV are detected automatically. Import outcomes first,
then JSON records:

```bash
python -m clinical_asr_api.import_data \
  --outcomes-csv examples/outcomes.csv \
  --visits-json examples/asr_json
```

## Run locally

This quick start is for checking API startup and data storage. `/predict` will
remain unavailable until you complete the model training step below with
`--fit-final` and point `CLINICAL_ASR_MODEL_DIR` at the generated model files.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
uvicorn clinical_asr_api.main:app --app-dir src --host 127.0.0.1 --port 8000
```

By default the database is `data/research.sqlite3`; override it with
`CLINICAL_ASR_DB`. Do not bind to a public or shared network. The database is
created automatically.

```bash
python -m clinical_asr_api.import_data \
  --visits-json examples/asr_json \
  --outcomes-csv examples/outcomes.csv
```

The CLI imports the CSV outcomes/visit links first, then imports the ASR
records by matching their audio filename to `dir_name`. It also retains
compatibility with the earlier participant/visit JSON and outcome CSV format.

```bash
curl -X POST http://127.0.0.1:8000/participants/P001/visits \
  -H 'Content-Type: application/json' \
  -d '{"participant_id":"P001","visit_id":"visit-3","responses":[{"question_id":"Q1","text":"Synthetic answer","timestamp":"2026-07-14T10:00:00Z"}]}'
curl -X POST http://127.0.0.1:8000/participants/P001/visits/visit-1/outcome \
  -H 'Content-Type: application/json' \
  -d '{"gad7_total":5,"moca_subscores":{"attention":4}}'
curl http://127.0.0.1:8000/participants/P001
```

## API draft

- `GET /health`
- `POST /participants/{participant_id}/visits` — create/update a visit and its
  transcripts. Updating replaces that visit's response rows but preserves its
  separately saved outcome.
- `POST /participants/{participant_id}/visits/{visit_id}/outcome` — save
  optional target values for an existing visit.
- `GET /participants/{participant_id}` — retrieve visits, transcript rows, and
  outcomes.
- `POST /predict` — accept one ASR JSON object or a list of question records
  from the same visit and return local model predictions.

The API has a local prediction endpoint for fitted artifacts. Evaluation
metrics and plots are produced offline from labeled holdout/CV data; they
cannot be calculated from one unlabeled session.

## Participant-independent baseline evaluation

After importing data, run both a participant-grouped 80/20 holdout and 5-fold
grouped cross-validation on the remaining 80% training participants, then
refit the selected baseline on all available training data:

```bash
python -m clinical_asr_api.train \
  --database data/research.sqlite3 \
  --output-dir data/evaluation \
  --cv-folds 5 \
  --fit-final \
  --model-dir data/models
```

By default, diagnosis (`DIAG`) uses TF-IDF plus logistic regression. PHQ-9,
GAD-7, MoCA total, and each available MoCA subscore use TF-IDF plus Ridge
regression. Optional `roberta` and `bert` backends use frozen pretrained
embeddings: each question is encoded separately and put into its stable Q1-Q14
feature slot, then the visit-level vectors are fit with Logistic Regression or
Ridge. This preserves prompt identity and makes missing questions zero-filled.
Age and gender are not model features. Missing outcome labels are excluded
separately per target, never imputed as zero.

Select the backend with `--model-backend`. Transformer backends require the
optional PyTorch/Transformers dependencies and download the selected pretrained
weights from Hugging Face on first use. On Intel Macs, the installed Python
version matters: official PyTorch wheels are available for this platform with
Python 3.12, but not Python 3.13. This repository's default `.venv` may use
Python 3.13, so create a separate environment for RoBERTa/BERT instead of
replacing it:

```bash
python3.12 -m venv .venv-roberta
.venv-roberta/bin/python -m pip install --upgrade pip
.venv-roberta/bin/python -m pip install --index-url https://pypi.org/simple -e '.[test,transformers]'
```

For the transformer commands, use `.venv-roberta/bin/python` (not `.venv/bin/python`):

```bash
.venv-roberta/bin/python -m clinical_asr_api.train \
  --database data/research_deidentified/research.sqlite3 \
  --output-dir data/research_deidentified/evaluation \
  --cv-folds 5 \
  --model-backend roberta
```

To use BERT instead, select `--model-backend bert`. The defaults are
`FacebookAI/roberta-base` and `google-bert/bert-base-uncased`; `--encoder-model`
can specify another compatible Hugging Face encoder. Example:

```bash
.venv-roberta/bin/python -m clinical_asr_api.train \
  --database data/research_deidentified/research.sqlite3 \
  --output-dir data/research_deidentified/evaluation \
  --cv-folds 5 \
  --model-backend bert \
  --encoder-model google-bert/bert-base-uncased \
  --fit-final \
  --model-dir data/research_deidentified/models
```

Run the same evaluation command separately for `tfidf`, `roberta`, and/or
`bert` to compare them on identical participant-grouped splits. Every generated
artifact identifies its backend in its filename and CSV content, for example
`predictions_roberta.csv`, `metrics_roberta.csv`, `summary_roberta.md`,
`diagnosis_cv_roberta_confusion.png`, `manifest_roberta.json`, and
`diagnosis_roberta.joblib`. Inference selects the manifest using
`CLINICAL_ASR_MODEL_BACKEND=tfidf|roberta|bert`; the returned JSON includes
`model_backend`, and its plot path is suffixed with the backend name.

Transformer embeddings are cached once per visit during an evaluation run, but
the encoder itself is not fine-tuned. Compare scores on human-labeled data; a
pretrained encoder is not guaranteed to outperform TF-IDF, and its embedding
contributions are not word-level explanations.

The splitter groups on `research_ID`; repeat visits cannot appear on both sides
of a fold. The holdout reserves approximately 20% of participant groups and
the 5-fold CV uses only the remaining training participants, so the two
prediction sets do not overlap. CV gives one out-of-fold prediction per
eligible training visit. Continuous scores are stratified using temporary rank
bins for fold balance; the model still predicts the original numeric score.
Metrics are reported at both visit and participant units. Participant-level
rows average a participant's regression outcomes/predictions across their
evaluated visits; diagnosis uses the modal actual visit label and the mean of
visit-level class probabilities. This summary treats repeat visits as one
participant observation and is reported alongside, not instead of, visit-level
metrics.

The evaluation directory contains backend-suffixed files, including:

- `predictions_<backend>.csv`: actual and predicted values, backend, fold, participant/visit IDs,
  evaluation scope, and class probability JSON where applicable
- `predictions_participant_<backend>.csv`: predictions aggregated to one row per
  participant, target, and evaluation scope, with visit count and visit values
- `metrics_<backend>.csv`: holdout and pooled out-of-fold accuracy, balanced accuracy,
  macro F1, macro and per-class sensitivity/specificity, MAE, RMSE, R2, and
  fold mean/SD; diagnosis includes macro one-vs-rest ROC AUC. The report and CSV
  include 95% participant-cluster bootstrap percentile intervals for available
  metrics (500 resamples); intervals can be unavailable when too few valid
  class-preserving resamples are possible.
- `question_coverage_<backend>.csv`: nonempty/missing visit transcript count for Q1-Q14
- `summary_<backend>.md` and suffixed PNG plots: confusion matrices and one-vs-rest ROC for
  diagnosis; predicted-vs-actual/error-bar and residual plots for scores; a
  question coverage plot
- `data/models/manifest_<backend>.json` and one backend-suffixed `.joblib` per target when `--fit-final`
  is provided

The classification probabilities are uncalibrated. API score intervals use
the empirical 90th percentile of CV absolute errors; plot error bars use the
corresponding evaluation residuals. Neither is a formal confidence interval.
Fold CV is for evaluation, not a production model:
`--fit-final` refits one final pipeline per target on all eligible labeled
participants after evaluation. Preserve an independent final test set if you
need an unbiased final performance estimate.

### Step-by-step examples

Run commands from the repository root. The examples below use `.venv/bin/...`
so they use the installed project environment even if the virtual environment
has not been activated. On Windows, use the equivalent `.venv\\Scripts\\...`
executables.

#### 1. Install and generate/read the synthetic input

Set up the environment once:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
```

Regenerate the deterministic synthetic cohort if needed:

```bash
.venv/bin/python examples/generate_synthetic_data.py
```

Inspect one source ASR record (this is a JSON file, not an audio file):

```bash
.venv/bin/python -m json.tool examples/asr_json/SYN_D003_V01_Q3.json
```

It contains `audio_file`, `duration`, `transcript`, and word timestamps.
`SYN_D003_V01` matches a row's `dir_name` in `outcomes.csv`; `D003` is the
participant and `D003_visit1` is the visit. The API predicts from transcript
text and does not read or transcribe the WAV file.

#### 2. Import and read the synthetic cohort

Import outcomes first, then the ASR JSON records. Use a separate database and
output directory for this demo so it cannot overwrite another dataset:

```bash
.venv/bin/python -m clinical_asr_api.import_data \
  --database data/synthetic_demo/research.sqlite3 \
  --outcomes-csv examples/outcomes.csv \
  --visits-json examples/asr_json
```

Expected counts are 94 outcome/visit rows and 282 ASR records. To retrieve a
participant and their visits after starting the API in step 4, call:

```bash
curl http://127.0.0.1:8000/participants/D003
```

#### 3. Evaluate, then fit final models

The evaluation produces a participant-grouped 20% holdout and 5-fold CV on the
remaining training participants. This first command demonstrates the TF-IDF
classical baseline and writes its fitted artifacts for Step D:

```bash
.venv/bin/python -m clinical_asr_api.train \
  --database data/synthetic_demo/research.sqlite3 \
  --output-dir data/synthetic_demo/evaluation \
  --cv-folds 5 \
  --model-backend tfidf \
  --fit-final \
  --model-dir data/synthetic_demo/models
```

Open `data/synthetic_demo/evaluation/summary_tfidf.md` for metrics and plot
links. The directory also contains `predictions_tfidf.csv`, `metrics_tfidf.csv`,
`question_coverage_tfidf.csv`, and suffixed PNG plots. The model directory
contains `manifest_tfidf.json` and one TF-IDF `.joblib` per fitted target. The
CV/holdout models measure evaluation performance; the final refit models are
separate artifacts for prediction. Synthetic metrics and models are
demonstrations only.

To use RoBERTa instead, install RAG support into the Python 3.12 environment
and run the same database/splits with that backend. Use its matching metrics
file in Step C and its model directory/backend setting in Step D:

```bash
.venv-roberta/bin/python -m pip install --index-url https://pypi.org/simple -e '.[test,transformers,rag]'
.venv-roberta/bin/python -m clinical_asr_api.train \
  --database data/synthetic_demo/research.sqlite3 \
  --output-dir data/synthetic_demo/evaluation \
  --cv-folds 5 \
  --model-backend roberta \
  --fit-final \
  --model-dir data/synthetic_demo/models
```

#### C. Compare Llama/RAG on the same held-out participants

Install the optional LangChain/LangGraph dependencies in the environment you
will use to run the API/evaluator, and make sure Ollama is running:

```bash
.venv/bin/python -m pip install -e '.[test,rag]'
ollama pull llama3.1
ollama pull nomic-embed-text
```

No `data/approved_evidence` folder is required for evaluation: each fold's RAG
examples are built from that fold's training visits and human labels. Do not
use the static full-cohort demo index for CV; it can contain held-out labels.
Start with the diagnosis holdout smoke test, comparing against the TF-IDF
metrics produced in Step 3:

```bash
.venv/bin/python -m clinical_asr_api.evaluate_agentic \
  --database data/synthetic_demo/research.sqlite3 \
  --output-dir data/synthetic_demo/agentic_evaluation \
  --model llama3.1 \
  --targets diagnosis \
  --evaluation-scope holdout \
  --classical-metrics data/synthetic_demo/evaluation/metrics_tfidf.csv
```

The commands above use TF-IDF and `.venv`. If Step 3 used RoBERTa, use
`.venv-roberta/bin/python` for the evaluator and use
`--classical-metrics data/synthetic_demo/evaluation/metrics_roberta.csv` instead.

Then run the full holdout plus CV comparison when ready. This can take a long
time with local Llama on a CPU; progress is printed per fold and visit:

```bash
.venv/bin/python -m clinical_asr_api.evaluate_agentic \
  --database data/synthetic_demo/research.sqlite3 \
  --output-dir data/synthetic_demo/agentic_evaluation \
  --model llama3.1 \
  --targets diagnosis,phq9_total,gad7_total,moca_total,moca_subscores \
  --evaluation-scope both \
  --classical-metrics data/synthetic_demo/evaluation/metrics_tfidf.csv
```

For RoBERTa, use `.venv-roberta/bin/python` and the RoBERTa metrics path here
too.

This writes separate agentic predictions, metrics, and report files plus a
comparison CSV. Llama emits hard labels rather than class probabilities, so
agentic diagnosis AUC is unavailable. These synthetic results only test the
workflow; they are not clinical evidence.

#### 4. Start the local API and infer on a new visit

Start the API in a terminal that stays open. The example below enables both the
classical TF-IDF models and local Llama/RAG proposals. The static index built
from `examples` is only for a synthetic smoke test; for research, index
approved sources and eligible training examples only:

```bash
.venv/bin/python -m clinical_asr_api.evidence_graph \
  --source-dir examples \
  --index-dir data/synthetic_demo/rag_index

CLINICAL_ASR_DB=data/synthetic_demo/research.sqlite3 \
CLINICAL_ASR_MODEL_DIR=data/synthetic_demo/models \
CLINICAL_ASR_MODEL_BACKEND=tfidf \
CLINICAL_ASR_RAG_ENABLED=true \
CLINICAL_ASR_RAG_INDEX=data/synthetic_demo/rag_index \
CLINICAL_ASR_OLLAMA_MODEL=llama3.1 \
CLINICAL_ASR_OLLAMA_EMBEDDING_MODEL=nomic-embed-text \
  .venv/bin/uvicorn clinical_asr_api.main:app --app-dir src \
  --host 127.0.0.1 --port 8000
```

If Step 3 fitted RoBERTa, run Uvicorn from `.venv-roberta/bin/uvicorn` and set
`CLINICAL_ASR_MODEL_BACKEND=roberta`; keep the same model directory. The API
loads `manifest_<backend>.json`, so the backend must match the fitted artifact.

In another terminal, submit all available questions for one new visit together
as a JSON array. All records must identify the same visit in `audio_file`;
replace the directory and filename prefix with your unseen session's ASR files:

```bash
curl http://127.0.0.1:8000/health
.venv/bin/python -c 'import json,pathlib; p=pathlib.Path("/path/to/new_asr_json"); print(json.dumps([json.loads(f.read_text()) for f in sorted(p.glob("NEW_SESSION_Q*.json"))]))' \
  > /tmp/new-visit.json
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  --data-binary @/tmp/new-visit.json
```

The response contains classical `predictions`, separate `agentic_prediction`,
`evidence_analysis`, the question transcripts used, missing question IDs, and
`visualization_url`. Open the returned URL to view the new visit against the
fitted training cohort. This inference plot is not a new evaluation report;
accuracy and other evaluation metrics remain in the offline Step 3/C reports.
The bundled index and sample inputs are synthetic smoke-test fixtures only;
they do not count as unseen clinical data or meaningful model evaluation.

#### Use your own research data

Use only data permitted in your institution's approved environment, and
de-identify it first. This prototype's SQLite database is unencrypted and the
API has no authentication; do not import identifiable patient data into it.
Keep the CSV headers described above and ensure each row's `dir_name` uniquely
matches the prefix in its ASR JSON `audio_file` (for example
`DIRNAME_Q1.wav`). Import into a new database:

```bash
.venv/bin/python -m clinical_asr_api.import_data \
  --database data/research_deidentified/research.sqlite3 \
  --outcomes-csv /path/to/deidentified_outcomes.csv \
  --visits-json /path/to/deidentified_asr_json
```

Then evaluate and fit models using separate output locations:

```bash
.venv/bin/python -m clinical_asr_api.train \
  --database data/research_deidentified/research.sqlite3 \
  --output-dir data/research_deidentified/evaluation \
  --cv-folds 5 \
  --fit-final \
  --model-dir data/research_deidentified/models
```

Set `CLINICAL_ASR_DB` and `CLINICAL_ASR_MODEL_DIR` to those same paths when
starting the local API. Keep a genuinely untouched participant-level test
cohort aside if you need an unbiased final performance estimate; the
`--fit-final` models are refit on all eligible labeled data after evaluation.

#### Online/production status

This repository is **not ready to be exposed online or used in production**.
The local API has no authentication or authorization, the database is
unencrypted, and the models are text-only research baselines with no clinical
validation. Do not bind it to `0.0.0.0` or a public/shared network, and do not
use its outputs to make care decisions. A production deployment would first
require an approved privacy/security architecture (including access control,
transport and storage protections, audit/retention policies, and operational
monitoring), plus independent clinical and technical validation. The current
safe example is a loopback-only local demonstration.

The `/predict` response keeps `predictions` (classical), `agentic_prediction`
(Llama/RAG), and `evidence_analysis` separate. Classical model associations
are not causal explanations; agentic scores and labels are unvalidated
hypotheses. An unlabeled request cannot produce accuracy/fit metrics; use the
saved evaluation reports and plots for those.

Response shape (values abbreviated):

```json
{
  "question_transcripts": {"Q1": "A person is beside a table.", "Q3": "paper, picture"},
  "questions_missing_or_empty": ["Q2", "Q4"],
  "predictions": {
    "diagnosis": {
      "predicted_class": "MCI",
      "class_probabilities": {"HC": 0.3, "MCI": 0.5, "dementia": 0.2},
      "probabilities_calibrated": false
    },
    "phq9_total": {
      "estimate": 3.4,
      "empirical_90pct_interval": [0.1, 6.7],
      "interval_is_formal_confidence_interval": false
    }
  }
}
```

The numbers above only illustrate the response format; they are not results
from real data.

### Optional local Llama evidence retrieval

The supervised diagnosis and score models remain scikit-learn pipelines. An
optional local LangGraph workflow can retrieve approved protocol/codebook
documents and human-reviewed examples, then produce quote-grounded observations
for review. It does not create or change diagnosis/score predictions. Evidence
findings are hypothesis-generating, not clinical explanations or proof.

Install the optional integration and pull the local generation and embedding
models with Ollama:

```bash
.venv/bin/python -m pip install -e '.[test,rag]'
ollama pull llama3.1
ollama pull nomic-embed-text
```

The source directory is not created or populated automatically. For a software
smoke test, index the bundled synthetic corpus (not clinical evidence):

```bash
.venv-roberta/bin/python -m clinical_asr_api.evidence_graph \
  --source-dir examples \
  --index-dir data/synthetic_demo/rag_index
```

For real research workflows, create a source directory and put only approved,
de-identified material in it. Supported files are `.csv`, `.json`, `.md`, and
`.txt`; CSV rows and JSON list entries are indexed as separate documents. The
directory must contain at least one supported, nonempty file. The index command
copies normalized source text to the configured local index directory:

```bash
.venv/bin/python -m clinical_asr_api.evidence_graph \
  --source-dir data/approved_evidence \
  --index-dir data/rag_index
```

At API startup, local Ollama embeddings build an in-memory vector index from
those documents. Enable the evidence workflow and point the API at the index:

```bash
CLINICAL_ASR_RAG_ENABLED=true \
CLINICAL_ASR_RAG_INDEX=data/rag_index \
CLINICAL_ASR_OLLAMA_MODEL=llama3.1 \
CLINICAL_ASR_OLLAMA_EMBEDDING_MODEL=nomic-embed-text \
  .venv/bin/uvicorn clinical_asr_api.main:app --app-dir src \
  --host 127.0.0.1 --port 8000
```

The `/predict` response returns two distinct prediction types:

- `predictions`: classical supervised-model outputs from the selected TF-IDF,
  RoBERTa, or BERT backend
- `agentic_prediction`: an independent local Llama proposal based on the input
  transcript and retrieved approved protocol/example documents, with its own
  proposed diagnosis, available score estimates, exact transcript quotes, and
  source IDs. Empty or unsupported scores can be null; estimates are not
  calibrated or validated.

`evidence_analysis` separately reports transcript clues relative to the
classical outputs. The agentic model does not see those classical predictions
when generating its proposal, and neither output is allowed to overwrite the
other. The response also returns `visualization_url`; opening that URL shows
the predicted class probabilities beside training-cohort class shares and each
score estimate against its training distribution. Score bands are empirical
cross-validation errors, not clinical thresholds or formal confidence
intervals. Plots are stored under the model directory's `prediction_plots`
folder by default.

The classical and agentic pipelines have separate evaluation outputs. The
agentic evaluator below reuses the participant-grouped splits and reports its
own metrics; it does not use or change the classical model's predictions. Its
RAG index is rebuilt from training-fold examples, never held-out participant
labels. Keep human-reviewed labels as ground truth. There is no automatic
"high accuracy" promotion threshold: define acceptance criteria on an
independent, representative, human-labeled cohort. The bundled synthetic
cohort is only a software demonstration and provides no evidence of clinical
performance.

#### Evaluate Llama/RAG on the same splits

The agentic evaluator reuses the same participant-grouped split algorithm and
seeds as the classical evaluator. It automatically builds fold-specific RAG
evidence from that fold's training visits and human labels, then evaluates only
held-out visits. An optional `--protocol-dir` adds the same approved reference
documents to every fold. Do not point this evaluator at the static full-cohort
`rag_index`; that index may include held-out labels.

Start with diagnosis to confirm Ollama and the RAG workflow, then add score
targets. Each held-out request includes all question transcripts for that visit.
The evaluator calls the LLM once per target and held-out visit, so evaluating
all MoCA subscores can take considerably longer than the diagnosis-only run.

```bash
.venv-roberta/bin/python -m clinical_asr_api.evaluate_agentic \
  --database data/synthetic_demo/research.sqlite3 \
  --output-dir data/synthetic_demo/agentic_evaluation \
  --model llama3.1 \
  --targets diagnosis \
  --evaluation-scope holdout \
  --classical-metrics data/synthetic_demo/evaluation/metrics_roberta.csv
```

To evaluate all configured targets, use:

```bash
.venv-roberta/bin/python -m clinical_asr_api.evaluate_agentic \
  --database data/synthetic_demo/research.sqlite3 \
  --output-dir data/synthetic_demo/agentic_evaluation \
  --model llama3.1 \
  --targets diagnosis,phq9_total,gad7_total,moca_total,moca_subscores \
  --evaluation-scope both \
  --classical-metrics data/synthetic_demo/evaluation/metrics_roberta.csv
```

If you have approved external protocol/codebook documents, provide their
directory with `--protocol-dir data/approved_evidence`. That directory must
contain supported non-empty `.csv`, `.json`, `.md`, or `.txt` files. It is
optional: fold training examples are generated from the database automatically.
The output includes `predictions_agentic_<model>.csv`,
`predictions_agentic_participant_<model>.csv`, `metrics_agentic_<model>.csv`,
and `summary_agentic_<model>.md`. Metrics include classification and regression
measures plus participant-clustered 95% intervals. Llama does not emit class
probabilities, so AUC is explicitly unavailable for this path. Unanswered
outputs are retained and counted rather than silently treated as correct.
When `--classical-metrics` is supplied, the run also writes a
`comparison_<classical>_vs_agentic_<model>.csv` with side-by-side estimates and
confidence intervals. It computes metric deltas only when observation counts,
participant counts, and the actual visit/participant IDs match; otherwise the
row is marked unpaired. The comparison requires the classical evaluation to
have used the same database, split seeds, and target definitions.
If the agentic run has already finished, create or refresh only the comparison
without calling Ollama again:

```bash
.venv-roberta/bin/python -m clinical_asr_api.evaluate_agentic \
  --output-dir data/synthetic_demo/agentic_evaluation \
  --model llama3.1 \
  --classical-metrics data/synthetic_demo/evaluation/metrics_roberta.csv \
  --compare-existing
```

This compares model behavior on the same held-out split; it does not validate
agentic proposals as clinical diagnoses or questionnaire scores. Results on
the bundled synthetic cohort only demonstrate software behavior.

Run tests with `pytest`.
