# Entity-Aware Narrative Question Answering: A LangExtract-Augmented Pipeline for Small Language Models

This project investigates whether structured entity extraction preprocessing using Google's [LangExtract](https://github.com/google/langextract) library can improve question-answering accuracy of small open-weight language models (1B–30B parameters) on a narrative comprehension benchmark.

Using Shakespeare's *Romeo and Juliet* as a test corpus, we construct a 1,068-row preprocessed dataset and a 60-question evaluation set spanning three difficulty levels (easy, medium, hard). LangExtract, with Gemini 2.5 Flash as the extraction backend, produces a semantic overview of characters, relationships, events, locations, and themes, which is prepended to the full dataset before querying small language models via OpenRouter.

## Pipeline Overview

```
Dataset CSV → format as text → LangExtract extraction → structured overview
                                                              ↓
Questions CSV → format prompt with overview + full dataset → SLM → answers → verifier → scores
```

**Three stages:**

1. **Entity Extraction** — LangExtract processes the formatted dataset text to extract structured entities across 7 classes: `character`, `relationship`, `emotion`, `event`, `location`, `object`, `theme`
2. **Context Augmentation** — Extracted entities are organized into a compact semantic overview (~2K tokens) and prepended to the full dataset (~48K tokens)
3. **Question Answering** — Small language models receive the augmented context and answer benchmark questions. A verifier LLM evaluates answers against ground truth.

## Project Structure

```
├── bench/                          # Core pipeline module
│   ├── ner_pipeline.py             # LangExtract entity extraction + formatting
│   ├── runner.py                   # QA benchmark runner (with NER integration)
│   ├── config.py                   # Configuration (models, API settings, paths)
│   ├── data_loader.py              # CSV loading and dataset formatting
│   ├── evaluator.py                # LLM-based answer verification
│   ├── openrouter.py               # OpenRouter API client with rate limiting
│   └── prompts.py                  # System/user prompt templates
├── data/
│   ├── romeo_juliet_preprocessed.csv   # Preprocessed play dataset (1,068 rows)
│   └── benchmark_questions.csv         # 60 evaluation questions with ground truth
├── results/                        # Per-model results
│   └── <model-name>/
│       ├── answers_before_ner.csv          # Baseline (raw CSV context)
│       ├── answers_after_ner_langextract.csv  # LangExtract-augmented
│       └── _ner_cache/extraction.json      # Cached entity extractions
├── run_benchmark.py                # CLI entry point for running benchmarks
├── evaluate_results.py             # CLI entry point for evaluating answers
├── test_ner.py                     # Standalone NER extraction test
├── visualize_results.ipynb         # Jupyter notebook for result visualization
└── requirements.txt                # Python dependencies
```

## Setup

### Prerequisites

- Python 3.10+
- An [OpenRouter](https://openrouter.ai/) API key

### Installation

```bash
# Clone the repository
git clone https://github.com/inacior/Entity-Aware-Narrative-Question-Answering-A-LangExtract-Augmented-Pipeline-for-Small-Language-Models.git
cd Entity-Aware-Narrative-Question-Answering-A-LangExtract-Augmented-Pipeline-for-Small-Language-Models

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Create a .env file with your OpenRouter API key
echo "OPENROUTER_API_KEY=your_key_here" > .env
```

## Usage

### 1. Test NER Extraction

Run the LangExtract pipeline standalone to see the structured entity overview:

```bash
python test_ner.py
```

This extracts entities from the dataset and saves the structured output to `ner_output.txt`.

### 2. Run Benchmark

Run a model **with** LangExtract augmentation:

```bash
python run_benchmark.py --model gemma-3-4b --use-ner
```

Run a model **without** LangExtract (baseline — raw CSV only):

```bash
python run_benchmark.py --model gemma-3-4b --no-ner
```

Run a dry run (no API calls, mock answers):

```bash
python run_benchmark.py --model gemma-3-4b --use-ner --dry-run
```

### 3. Evaluate Answers

Evaluate previously-generated answers using a verifier LLM:

```bash
python evaluate_results.py --results-file results/gemma-3-4b/answers.csv
```

### 4. Visualize Results

Open the Jupyter notebook to explore accuracy comparisons:

```bash
jupyter notebook visualize_results.ipynb
```

## Available Models

| Model | OpenRouter ID | Parameters |
|-------|---------------|------------|
| Gemma 3 4B | `google/gemma-3-4b-it` | 4B |
| Llama 3.2 1B | `meta-llama/llama-3.2-1b-instruct` | 1B |
| Llama 3.2 3B | `meta-llama/llama-3.2-3b-instruct` | 3B |
| Ministral 3B | `mistralai/ministral-3b-2512` | 3B |
| Phi-4 Mini | `microsoft/phi-4-mini-instruct` | 3.8B |
| Mistral Small 3.2 | `mistralai/mistral-small-3.2-24b-instruct-2506` | 24B |
| Qwen3 30B A3B | `qwen/qwen3-30b-a3b-instruct-2507` | 30B (MoE) |

**Baseline model**: GPT-5.4 (frontier performance ceiling)

**Verifier model**: GPT-5.4-mini (answer evaluation)

## Results Summary

Excluding the context-limited Llama 1B, LangExtract improves:

- **Mean strict accuracy**: 30.6% → 36.7% (+6.1 points)
- **Mean lenient accuracy**: 65.6% → 68.1% (+2.5 points)
- **Hard questions (strict)**: 26.9% → 36.1% (+9.2 points)

The largest gains materialize on hard questions requiring relational and causal reasoning, demonstrating that compact, globally organized entity structure reduces narrative search burden more effectively than raw text alone.

Full results (before/after NER) are in the `results/` directory for each model.

## Key Dependencies

- [langextract](https://github.com/google/langextract) — Structured entity extraction with LLM backends
- [openai](https://github.com/openai/openai-python) — OpenAI-compatible API client (used for OpenRouter)
- [pandas](https://pandas.pydata.org/) — Data loading and manipulation
- [python-dotenv](https://github.com/theskumar/python-dotenv) — Environment variable management
- [tqdm](https://github.com/tqdm/tqdm) — Progress bars

## LangExtract Configuration

The extraction uses `google/gemini-2.5-flash` via OpenRouter with these parameters:

- **Extraction classes**: character, relationship, emotion, event, location, object, theme
- **Extraction passes**: 1
- **Max workers**: 5
- **Max char buffer**: 50,000
- **Grounding filter**: Only extractions whose text appears verbatim in the source are retained
