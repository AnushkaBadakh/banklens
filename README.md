# BankLens

Banking risk analytics in Python. It scores transactions for fraud with a machine learning model and triages customer complaints with an LLM, both served through one FastAPI service.

```
 PaySim-style transactions ──┐                       ┌── /score-transaction     (fraud risk)
                             ├─► ETL ─► Model / LLM ─┤
 CFPB-style complaint text ──┘                       └── /summarize-complaint   (category, priority, summary)
```

## What it demonstrates

| Area | Where |
|---|---|
| OOP design, separation of concerns | `Loader`, `Validator`, `FeatureBuilder`, `FraudModel`, `ComplaintAnalyser` |
| Pandas / NumPy data work, structured and unstructured data | `src/banklens/etl/` |
| ML on imbalanced data (class weights, threshold tuning, precision/recall) | `src/banklens/models/` |
| GenAI with guardrails (strict JSON validation, fallback, PII masking, prompt-injection hygiene) | `src/banklens/genai/` |
| REST API with typed schemas | `src/banklens/api/` |
| Testing, linting, CI, Docker | `tests/`, `.github/workflows/ci.yml`, `Dockerfile` |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python -m banklens.models.train --generate-rows 50000   # creates data + trains + saves the model
uvicorn banklens.api.main:app --reload                  # http://localhost:8000/docs
```

Try it:

```bash
curl -s localhost:8000/score-transaction -H 'content-type: application/json' -d '{
  "step": 12, "type": "TRANSFER", "amount": 181000,
  "oldbalanceOrg": 181000, "newbalanceOrig": 0,
  "oldbalanceDest": 0, "newbalanceDest": 0 }'

curl -s localhost:8000/summarize-complaint -H 'content-type: application/json' -d '{
  "text": "There is an unauthorized charge on my card and I did not make this purchase." }'
```

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Service status, whether a model is loaded, which LLM backend is active |
| POST | `/score-transaction` | Returns `fraud_probability`, `is_fraud`, `risk_level` (LOW, MEDIUM, HIGH) and the decision threshold |
| POST | `/summarize-complaint` | Returns `category`, `priority`, `summary`, the `backend` used and whether `fallback_used` |

Interactive docs: `/docs`. Invalid input returns 422. If no model file is loaded, scoring returns 503.

## Using the real datasets

The synthetic generators exist so everything runs offline. For real data:

* **Transactions:** download [PaySim from Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1) and run
  `python -m banklens.models.train --data path/to/PS_20174392719_1491204439457_log.csv`.
  The columns already match. PaySim has about 6.3 million rows and roughly 0.13% fraud, so expect different (and harder) numbers than on the synthetic data.
* **Complaints:** the [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/) loads with `DataLoader().load_complaints(path)`, which maps the CFPB column names and drops rows without a narrative.

## LLM backends

Choose with `BANKLENS_LLM_BACKEND`:

| Value | What it does | Needs |
|---|---|---|
| `rules` (default) | Offline keyword classifier | nothing |
| `anthropic` | Claude via the Messages API | `ANTHROPIC_API_KEY`, optional `BANKLENS_ANTHROPIC_MODEL` |
| `ollama` | Local model | Ollama running, optional `BANKLENS_OLLAMA_MODEL`, `OLLAMA_HOST` |

Whatever the backend returns goes through the same pipeline: the text is cleaned and personal identifiers (emails, card and account numbers) are masked before it leaves the process, the reply must parse as JSON and match a strict schema, and any failure (timeout, malformed output, invented category) falls back to the rule-based classifier and is flagged with `fallback_used: true`. The complaint is wrapped in delimiter tags, and tags inside customer text are stripped so a complaint cannot close the block and inject instructions.

### Live LLM Integration Test

Tested BankLens using a locally hosted **Llama 3.2 (3B)** model through Ollama.

| Check | Result |
|---|---|
| LLM backend | Ollama |
| Model | llama3.2:3b |
| Complaint category | Fraud |
| Priority | High |
| Fallback used | False |
| Card number masking | Verified |
| Email masking | Verified |

The live API test successfully generated a complaint summary with PII masked and without using the rule-based fallback.

![Live Ollama integration test](docs/images/llm-live.png)

### Prompt evaluation

30 hand-labelled complaints, llama3.2:3b, three runs (`python eval_llm.py`).

| Correct out of 30 | Without category definitions | With definitions |
|---|---:|---:|
| Category | 23-24 | 26-29 |
| Priority | 23-24 | 24-25 |

The keyword fallback scored 9 on category and 14 on priority. The test set
is small and was written to avoid obvious keywords, so these results are
early evidence, not expected production accuracy.

## Design decisions

* **One feature code path.** `FeatureBuilder` is the first step of the scikit-learn pipeline, so training and serving run identical code. This prevents train/serve skew.
* **Imbalanced classes.** Fraud is rare, so the forest uses `class_weight="balanced_subsample"`, the decision threshold is tuned on out-of-bag predictions from the training data only, and metrics are reported on a held-out split the tuning never touched. Accuracy is not reported because it is misleading for a highly imbalanced dataset (0.1294% fraud in this sample).
* **Fail loudly on bad data.** `TransactionValidator` reports every problem in one error instead of the first one found.
* **Dependency injection.** `create_app(model=..., analyser=...)` lets tests run with fakes, so the suite is fast, offline and needs no API key.

## Tests

```bash
pytest --cov=banklens --cov-report=term-missing
ruff check . && ruff format --check .
```

External HTTP calls are replaced with `httpx.MockTransport`, so the tests never touch the network.

## Docker

```bash
docker build -t banklens .
docker run -p 8000:8000 banklens
# with a real LLM:
docker run -p 8000:8000 -e BANKLENS_LLM_BACKEND=anthropic -e ANTHROPIC_API_KEY=... banklens
```

The image trains a demo model on synthetic data while building, so it works immediately.

## Project layout

```
src/banklens/
  config.py            shared constants and paths
  etl/                 loader, validator, features, synthetic data
  models/              fraud_model.py, train.py
  genai/               prompts, backends, complaint_analyser
  api/                 FastAPI app and schemas
tests/                 pytest suite
```

## Limitations

* Metrics on the bundled synthetic data show the pipeline works; they say nothing about performance on real transactions.
* `joblib` model files use pickle. Only load model files you trained yourself.
* There is no authentication, rate limiting or persistence. Add them before exposing the service publicly.
* The rule-based classifier is a keyword matcher. It is a safety net, not a substitute for a real LLM.



## PaySim Model Evaluation

BankLens was evaluated using a 500,000-transaction sample from the PaySim synthetic mobile-money dataset.

- Training set: 400,000 transactions
- Test set: 100,000 transactions
- Fraud cases in test set: 129
- Dataset sampling: Random sample with seed 42

### Model Comparison

| Metric | Random Forest | Logistic Regression |
|---|---:|---:|
| Precision | 0.9923 | 0.0496 |
| Recall | 1.0000 | 1.0000 |
| Average Precision | 1.0000 | 0.6590 |

**Note:** Both models are evaluated on the same synthetic PaySim data and may benefit from its artificial fraud patterns. Their results should not be interpreted as real-world banking performance.

Random Forest achieved a higher Average Precision score than Logistic Regression.

**Note:** The Random Forest uses a tuned threshold of 0.2625, while Logistic Regression uses the default 0.5 threshold. Therefore, precision and recall are not directly comparable between the two models. Average Precision is the more suitable comparison here.


### Why are the fraud scores so high?

| Feature set | Average Precision |
|---|---:|
| All features | 1.0000 |
| Pre-transaction only | 0.9965 |
| Balance features removed | 0.2369 |
| Transaction type only | 0.0054 |

The model benefits from strong patterns in PaySim's synthetic data.

In the training data, 98.46% of fraudulent transactions use the sender's entire previous balance, compared with 0.00% of legitimate transactions (rounded).

Additionally, the sender's balance consistency check identifies 79.95% of legitimate transactions as mismatches, compared with 0.19% of fraudulent transactions. This check uses post-transaction information.

The "balance features removed" experiment removes both previous and updated balance fields, along with balance-derived features.

The pre-transaction experiment shows that the model can still achieve high performance without post-transaction information. However, these results may reflect patterns specific to PaySim rather than real-world fraud behaviour.

The API still uses the full-feature model, so its fraud scores are for demonstration only.
### Findings and Visualizations

**1. Fraud rate by transaction type**

![Fraud rate by type](docs/images/fraud-by-type.png)

**2. Transaction amount distribution**

![Amount distribution](docs/images/amount-distribution.png)

**3. Precision-recall curve**

![Precision recall](docs/images/precision-recall.png)

**4. Threshold cost analysis**

![Threshold cost](docs/images/threshold-cost.png)

The cost analysis uses an assumed analyst review cost of 5 per flagged transaction. It is an illustrative experiment, not a measurement of actual banking costs or savings.

### Limitations

- PaySim is a simulated dataset and does not represent all real-world banking transaction patterns.
- Model performance on this dataset does not guarantee performance on live banking data.
- The threshold cost analysis depends on an assumed review cost.
- The rule-based complaint classifier uses keyword matching and is a fallback, not a replacement for a production LLM.
- The service currently has no authentication, rate limiting or persistence.
- Only load model files that you have trained and trust.
