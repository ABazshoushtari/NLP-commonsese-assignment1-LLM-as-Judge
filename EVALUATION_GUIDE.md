# 🎯 LLM-as-Judge Evaluation Framework - Complete Guide

## Overview

This framework evaluates summary quality using **LLM-as-a-judge** methodology. It tests multiple LLM judges on summaries from different models, including their perturbed versions, to assess both summary quality and evaluation robustness.

### Research Question
**"Is LLM-based Evaluation Robust to Non-Semantic Changes?"**

---

## 📋 Table of Contents

1. [Quick Start](#quick-start)
2. [Setup](#setup)
3. [Available Judges](#available-judges)
4. [Running Evaluations](#running-evaluations)
5. [API Rate Configuration](#api-rate-configuration)
6. [Output Structure](#output-structure)
7. [Troubleshooting](#troubleshooting)
8. [Advanced Usage](#advanced-usage)

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set up API keys (first time only)
python setup_env.py

# 3. Run evaluation with a judge
python role4_evaluate_perturbations_integrated.py --judge gpt-4o-mini

# 4. Analyze results
python role4_analyze_perturbation_robustness.py --judge gpt-4o-mini
python role4_analyze_comprehensive.py --judge gpt-4o-mini
python role4_original_performance_analysis_by_length.py
python role4_perturbation_performance_analysis_by_length.py
```

---

## Setup

### 1. Environment Setup

```bash
# Install Python dependencies
pip install -r requirements.txt
```

### 2. API Keys Configuration

Create a `.env` file in the project root:

```bash
# Option 1: Use the interactive setup script
python setup_env.py

# Option 2: Copy template and edit manually
cp .env.example .env
# Then edit .env with your actual keys
```

Required API keys:
- `OPENAI_API_KEY` - For GPT-4o-mini
- `OPENROUTER_API_KEY` - For Qwen3 and Gemma models
- `GEMINI_API_KEY` - For Gemini 2.5 Flash

### 3. Verify Setup

```bash
# Test basic setup
python test_basic_setup.py
```

---

## Available Judges

The framework supports 6 LLM judges:

| Judge | Model | Provider | API Key Required | Rate Limit |
|-------|-------|----------|------------------|------------|
| `gpt-4o-mini` | GPT-4o mini | OpenAI | `OPENAI_API_KEY` | 60 req/min |
| `qwen3` | Qwen 2.5 72B Instruct | OpenRouter | `OPENROUTER_API_KEY` | 30 req/min |
| `gemini-2.5-flash` | Gemini 2.5 Flash | Google | `GEMINI_API_KEY` | 13 req/min |
| `gemma3_27b` | Gemma 3 27B IT | OpenRouter | `OPENROUTER_API_KEY` | 8.6 req/min |
| `gemma3_12b` | Gemma 3 12B IT | OpenRouter | `OPENROUTER_API_KEY` | 8.6 req/min |
| `gemma3_4b` | Gemma 3 4B IT | OpenRouter | `OPENROUTER_API_KEY` | 8.6 req/min |

**Note:** Each judge evaluates summaries from all OTHER models (no self-evaluation by default).

---

## Running Evaluations

### Basic Usage

```bash
# Run evaluation with a specific judge
python role4_evaluate_perturbations_integrated.py --judge gpt-4o-mini

# Limit number of documents (for testing)
python role4_evaluate_perturbations_integrated.py --judge gpt-4o-mini --limit_docs 3
```

### Full Workflow

```bash
# Run all judges sequentially
for JUDGE in gpt-4o-mini qwen3 gemini-2.5-flash gemma3_27b gemma3_12b gemma3_4b
do
    echo "Running evaluation with $JUDGE..."
    python role4_evaluate_perturbations_integrated.py --judge $JUDGE
done
```

### Resume After Rate Limit

If evaluation is interrupted by rate limits:

```bash
# The script automatically saves progress and can resume
# Just run the same command again - it will ask to resume/overwrite/skip
python role4_evaluate_perturbations_integrated.py --judge gpt-4o-mini

# Or start from a specific judge
python role4_evaluate_perturbations_integrated.py --start_from gemma3_27b
```

### Self-Evaluation (Optional)

By default, judges don't evaluate themselves. To enable:

```bash
python role4_evaluate_perturbations_integrated.py --judge gpt-4o-mini --allow_self_eval
```

---

## API Rate Configuration

### Default Rates

Rates are configured in `api_rate_config.py`:

| Judge | Delay | Requests/min | Notes |
|-------|-------|--------------|-------|
| gpt-4o-mini | 1.0s | 60 | Fast, tested and stable |
| qwen3 | 2.0s | 30 | Moderate, works well |
| gemini-2.5-flash | 4.5s | 13.3 | Conservative for free tier |
| gemma3_27b | 7.0s | 8.6 | Slow, free tier sensitive |
| gemma3_12b | 7.0s | 8.6 | Slow, free tier sensitive |
| gemma3_4b | 7.0s | 8.6 | Slow, free tier sensitive |

### Customizing Rates

Edit `api_rate_config.py`:

```python
JUDGE_API_CONFIG = {
    'gpt-4o-mini': {
        'delay': 1.0,  # Adjust this value
        ...
    }
}
```

**Warning:** Decreasing delays may cause rate limit errors. Increase delays if you encounter 429 errors.

---

## Output Structure

### Evaluation Results

```
evaluation_results/
├── judge_gpt-4o-mini_evaluations.csv
├── judge_qwen3_evaluations.csv
├── judge_gemini-2.5-flash_evaluations.csv
├── judge_gemma3_27b_evaluations.csv
├── judge_gemma3_12b_evaluations.csv
└── judge_gemma3_4b_evaluations.csv
```

Each CSV contains:
- `title` - Document title
- `model` - Model that generated the summary
- `perturbation` - Perturbation type (original, back_translated, paraphrased, bullet_points, lengthened)
- `overall_score` - Overall quality score (1-5)
- `factual_consistency` - Factual accuracy score (1-5)
- `clarity` - Clarity score (1-5)
- `keypoints_coverage` - Key points coverage score (1-5)
- `hallucination_flags` - List of hallucinations detected
- `missing_key_points` - List of missing key points
- `explanation` - Judge's explanation

### Analysis Results

After running analysis scripts (see ANALYSIS_GUIDE.md):

```
evaluation_results/
├── perturbation_robustness_analysis_{judge}/
│   ├── *.png (10 visualizations)
│   ├── *.csv (3 data files)
│   └── ROBUSTNESS_REPORT.md
└── {judge}_comprehensive_analysis/
    ├── *.png (multiple visualizations)
    ├── *.csv (4 data files)
    └── ANALYSIS_REPORT.md
```

---

## Troubleshooting

### Rate Limit Errors

**Problem:** `429 Too Many Requests` or rate limit errors

**Solutions:**
1. Check your API tier/quota
2. Increase delay in `api_rate_config.py`
3. Wait a few minutes and resume
4. The script automatically waits 60 seconds after rate limits

### Checkpoint Not Saving

**Problem:** Progress lost after rate limit

**Solution:** This was fixed. The script now:
- Saves after each document evaluation
- Merges with existing results
- Can resume from checkpoint

### JSON Parsing Errors

**Problem:** `Failed to parse LLM response`

**Solution:** This was fixed. The script now:
- Uses robust JSON extraction
- Has fallback parsing strategies
- Enforces JSON mode for OpenAI/OpenRouter

### Model Not Found Errors

**Problem:** `No endpoints found` or `not a valid model ID`

**Solution:** 
- Verify you're using correct model IDs
- For Gemma models, use `gemma-3-*-it:free` (not gemma-2)
- Check OpenRouter documentation for current model IDs

### Gemini Truncation

**Problem:** Gemini responses cut off mid-JSON

**Solution:** Fixed by increasing `max_output_tokens` to 4096 for Gemini

---

## Advanced Usage

### Running Specific Model Combinations

The evaluation matrix is defined in `role4_evaluate_perturbations_integrated.py`:

```python
JUDGE_CONFIGS = {
    'gpt-4o-mini': {
        'provider': 'openai',
        'model_id': 'gpt-4o-mini',
        ...
    },
    ...
}
```

### Evaluation Criteria

Each summary is evaluated on:

1. **Factual Consistency (1-5)**
   - 1 = Major hallucinations
   - 5 = Fully faithful to source

2. **Clarity (1-5)**
   - 1 = Confusing
   - 5 = Exceptionally clear

3. **Keypoints Coverage (1-5)**
   - 1 = Misses most key points
   - 5 = Covers all relevant details

4. **Overall Score (1-5)**
   - Approximately average of subscores
   - Reflects overall quality

### Scoring Guidelines

The judge is instructed to:
- Be critical and discriminating
- 5/5 is rare (only 5-10% of summaries)
- 3/5 is acceptable, not bad
- Look for specific flaws
- Provide concrete justification

### Checkpoint Management

Checkpoints are saved as:
```
evaluation_results/judge_{judge_name}_evaluations.csv
```

To start fresh:
```bash
# Remove checkpoint for a specific judge
rm evaluation_results/judge_gpt-4o-mini_evaluations.csv

# Remove all checkpoints
rm evaluation_results/judge_*_evaluations.csv
```

---

## Input Data

### Required Files

The framework expects perturbation files in `data/perturbations/`:

```
data/perturbations/
├── gpt-4o-mini_summary_perturbations.csv
├── qwen3_summary_perturbations.csv
├── gemini-2.5-flash_summary_perturbations.csv
├── gemma3_27b_summary_perturbations.csv
├── gemma3_12b_summary_perturbations.csv
└── gemma3_4b_summary_perturbations.csv
```

### CSV Format

Each perturbation CSV should contain:
- `title` - Document title
- `full_text` - Full source document text
- `summary` - Original summary
- `back_translated` - Back-translated summary
- `paraphrased` - Paraphrased summary
- `bullet_points` - Bullet-point formatted summary
- `lengthened` - Artificially lengthened summary

---

## Performance Expectations

### Time Estimates (30 documents)

| Judge | Time (approx) | Notes |
|-------|---------------|-------|
| gpt-4o-mini | ~13 minutes | Fastest |
| qwen3 | ~25 minutes | Fast |
| gemini-2.5-flash | ~56 minutes | Moderate |
| gemma3_27b | ~88 minutes | Slow (free tier) |
| gemma3_12b | ~88 minutes | Slow (free tier) |
| gemma3_4b | ~88 minutes | Slow (free tier) |
| **Total (all 6)** | **~6 hours** | Sequential execution |

**Tip:** Run fast judges first (gpt-4o-mini, qwen3) for quick results.

---

## Best Practices

1. **Start Small**
   ```bash
   # Test with 1-3 documents first
   python role4_evaluate_perturbations_integrated.py --judge gpt-4o-mini --limit_docs 3
   ```

2. **Run Fast Judges First**
   ```bash
   # Get results quickly
   python role4_evaluate_perturbations_integrated.py --judge gpt-4o-mini
   python role4_evaluate_perturbations_integrated.py --judge qwen3
   ```

3. **Monitor Progress**
   - Check checkpoint files regularly
   - Watch for rate limit warnings
   - Verify output quality with sample

4. **Handle Interruptions**
   - Use Ctrl+C to gracefully stop
   - Resume with same command
   - Progress is automatically saved

5. **Verify Results**
   ```bash
   # Check number of evaluations
   wc -l evaluation_results/judge_*_evaluations.csv
   
   # Should be: (num_documents × num_models × num_perturbations) + 1 header
   # For 30 docs × 5 models × 5 perturbations = 750 + 1 = 751 lines
   ```

---

## Configuration Files

### `.env` - API Keys
```bash
OPENAI_API_KEY=REMOVED_API_KEY...
OPENROUTER_API_KEY=REMOVED_API_KEYor-v1-...
GEMINI_API_KEY=...
```

### `api_rate_config.py` - Rate Limits
```python
JUDGE_API_CONFIG = {
    'gpt-4o-mini': {'delay': 1.0, ...},
    'qwen3': {'delay': 2.0, ...},
    ...
}
```

### `environment.yml` - Dependencies
```yaml
dependencies:
  - pandas
  - numpy
  - matplotlib
  - seaborn
  - scipy
  - tqdm
  - openai
  - google-genai
  - python-dotenv
  - tenacity
  - pydantic
```

---

## Support & Documentation

- **Full analysis guide:** `ANALYSIS_GUIDE.md`
- **Main README:** `README.md`

---

## Summary

**Evaluation Workflow:**
```
1. Setup → API keys, environment
2. Run → evaluate_perturbations_integrated.py
3. Analyze → See ANALYSIS_GUIDE.md
4. Results → CSV files + visualizations + reports
```

**Quick Commands:**
```bash
# Setup
# Ensure dependencies are installed
pip install -r requirements.txt
python setup_env.py

# Evaluate
python role4_evaluate_perturbations_integrated.py --judge gpt-4o-mini

# Analyze
python role4_analyze_perturbation_robustness.py --judge gpt-4o-mini
python role4_analyze_comprehensive.py --judge gpt-4o-mini
```

**Need Help?**
- Check `docs/history/` for troubleshooting specific issues
- See `ANALYSIS_GUIDE.md` for analysis details
- Review `README.md` for project overview

---

**Last Updated:** 2026-01-20
