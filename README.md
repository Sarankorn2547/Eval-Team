# OpenThaiEval — LLM Evaluation Pipeline

Automated evaluation pipeline for benchmarking Thai language models against the [OpenThaiEval](https://github.com/iapp-technology/openthaieval) dataset. Loads questions, sends them to any OpenAI-compatible LLM endpoint (vLLM, Typhoon, etc.), extracts answers, and computes per-category accuracy.

## Project Structure

```
EVAL/
├── run_eval_multiple_qa.py      # Main pipeline entry-point
├── LOADER/
│   └── OpenThaiEvalLoader.py    # Data loader for OpenThaiEval
├── DATASET/
│   └── openthaieval/
│       └── data/test.parquet    # Benchmark data (1,232 questions)
└── results/                     # Evaluation output (JSON)
```

## Setup

```bash
pip install openai pandas pyarrow
```

Serve your model with an OpenAI-compatible endpoint (e.g. vLLM):

```bash
# Example: serve a model with vLLM
python -m vllm.entrypoints.openai.api_server \
    --model <model-path> \
    --host 0.0.0.0 \
    --port 8001
```

## Quick Start

```bash
# Run with defaults (a_level, local endpoint)
python run_eval_multiple_qa.py

# Quick test with 5 questions
python run_eval_multiple_qa.py --limit 5

# Full evaluation of all exam types
python run_eval_multiple_qa.py --exam_type all --max_model_len 4096 --max_tokens 512
```

## Pipeline Flow

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Load Data   │────▶│  Send to LLM │────▶│   Extract &  │────▶│  Save Result │
│  (Parquet)   │     │  (vLLM API)  │     │   Compare    │     │    (JSON)    │
└──────────────┘     └──────────────┘     └──────────────┘     └──────────────┘
```

1. **Load Data** — Reads `DATASET/openthaieval/data/test.parquet` via `OpenThaiEvalLoader`
2. **Send to LLM** — Sends each question as a completion request to the OpenAI-compatible endpoint
3. **Extract & Compare** — Extracts the answer `(1)`–`(5)` from the LLM response and compares with ground truth
4. **Save Results** — Writes a timestamped JSON file with config, metrics, and per-question details

## CLI Reference

### Data Options

| Flag | Default | Description |
|---|---|---|
| `--data_path` | `DATASET/openthaieval/data/test.parquet` | Path to the parquet data file |
| `--exam_type` | `a_level` | Exam category to evaluate (see list below) |
| `--answerable_only` | `off` | Skip unanswerable questions |

### LLM Endpoint Options

| Flag | Default | Description |
|---|---|---|
| `--base_url` | `http://127.0.0.1:8001/v1` | OpenAI-compatible API base URL |
| `--api_key` | env `OPENAI_API_KEY` or `dummy` | API key for the endpoint |
| `--model` | `datathai-smoke` | Model name to pass to the API |

### Generation Options

| Flag | Default | Description |
|---|---|---|
| `--strategy` | `direct` | Prompting strategy: `direct`, `cot`, `few_shot` |
| `--max_tokens` | `32` | Max tokens for LLM generation |
| `--max_model_len` | `512` | Model's maximum context length in tokens |
| `--limit` | all questions | Cap number of questions (for quick tests) |

### Retry Options

| Flag | Default | Description |
|---|---|---|
| `--max_retries` | `3` | Max retry attempts per question on API errors |
| `--retry_delay` | `2.0` | Seconds to wait between retries |

### Output Options

| Flag | Default | Description |
|---|---|---|
| `--output_dir` | `results/` | Directory for result JSON files |

## Exam Types

| Exam Type | Description | Questions |
|---|---|---|
| `all` | All types combined | 1,232 |
| `a_level` | A-Level Mathematics | 120 |
| `tgat` | Thai General Aptitude Test | 50 |
| `tpat1` | Thai Professional Aptitude Test 1 | 40 |
| `investment_consult` | Investment Consultant Certification | 25 |
| `facebook_belebele_th` | Facebook Belebele Thai | 200 |
| `xcopa_th` | XCOPA Thai | 200 |
| `xnli_th` | XNLI Thai | 200 |
| `onet_m3_thai` | O-NET Grade 9 — Thai | 29 |
| `onet_m3_social` | O-NET Grade 9 — Social Studies | 20 |
| `onet_m3_math` | O-NET Grade 9 — Mathematics | 20 |
| `onet_m3_science` | O-NET Grade 9 — Science | 41 |
| `onet_m3_english` | O-NET Grade 9 — English | 32 |
| `onet_m6_thai` | O-NET Grade 12 — Thai | 65 |
| `onet_m6_math` | O-NET Grade 12 — Mathematics | 25 |
| `onet_m6_social` | O-NET Grade 12 — Social Studies | 60 |
| `onet_m6_science` | O-NET Grade 12 — Science | 45 |
| `onet_m6_english` | O-NET Grade 12 — English | 60 |

## Prompting Strategies

### Direct (default)

```
{instruction}
{input}
คำตอบ:
```

### Chain-of-Thought (`cot`)

```
{instruction}
{input}
ให้อธิบายขั้นตอนการคิดก่อนตอบ:
ขั้นตอนการคิด:
```

### Few-Shot (`few_shot`)

```
ตัวอย่าง:
คำถาม: เลือกคำตอบที่ถูกต้อง
(1) ตัวเลือก A
(2) ตัวเลือก B
คำตอบ: (1)

คำถาม: {instruction}
{input}
คำตอบ:
```

## Features

### Automatic Context Management

The pipeline queries the vLLM `/tokenize` endpoint to get exact token counts before sending each question. If a prompt exceeds the model's context window (`max_model_len`), it is automatically truncated with a marker appended:

```
...beginning of question... [...truncated...]
```

### Retry with Error Handling

- **Context-length errors** → prompt is truncated more aggressively and retried immediately
- **Transient API errors** (rate limits, timeouts) → waits `retry_delay` seconds and retries up to `max_retries` times
- **All retries exhausted** → question is marked as incorrect, pipeline continues

### Answer Extraction

Extracts answers from raw LLM output in priority order:

1. Regex match for `(1)` through `(5)`
2. Leading bare digit `1`–`5` → wrapped as `(n)`
3. First 10 characters (fallback)

## Output Format

Results are saved as JSON to `results/{timestamp}_{exam_type}_results.json`:

```json
{
  "timestamp": "20260606_192545",
  "config": {
    "exam_type": "a_level",
    "strategy": "direct",
    "base_url": "http://127.0.0.1:8001/v1",
    "model": "typhoon-7b",
    "max_tokens": 512,
    "max_model_len": 4096,
    "max_retries": 3,
    "retry_delay": 2.0
  },
  "metrics": {
    "overall_accuracy": 0.85,
    "total_questions": 120,
    "total_correct": 102,
    "category_analysis": {
      "a_level": {
        "accuracy": 0.85,
        "correct": 102,
        "total": 120
      }
    }
  },
  "detailed_results": [
    {
      "question_id": "746",
      "exam_type": "a_level",
      "predicted": "(5)",
      "ground_truth": "(5)",
      "correct": true,
      "truncated": false,
      "raw_response": "(5)"
    }
  ]
}
```

## Examples

```bash
# Evaluate O-NET Grade 12 Thai with chain-of-thought
python run_eval_multiple_qa.py \
    --exam_type onet_m6_thai \
    --strategy cot \
    --max_tokens 512 \
    --max_model_len 4096

# Evaluate all questions against a remote endpoint
python run_eval_multiple_qa.py \
    --exam_type all \
    --base_url https://api.opentyphoon.ai/v1 \
    --model typhoon-7b \
    --max_tokens 512 \
    --max_model_len 4096

# Quick smoke test with aggressive retries
python run_eval_multiple_qa.py \
    --limit 10 \
    --max_retries 5 \
    --retry_delay 1.0
```

## License

Apache-2.0
