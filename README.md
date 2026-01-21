# 🎯 LLM-as-Judge Evaluation Framework

A comprehensive framework for evaluating summary quality using LLM-as-a-judge methodology and testing robustness to non-semantic perturbations.

---

## 📚 Documentation

### Quick Start
1. **[EVALUATION_GUIDE.md](EVALUATION_GUIDE.md)** - Complete guide to running evaluations
2. **[ANALYSIS_GUIDE.md](ANALYSIS_GUIDE.md)** - Complete guide to analyzing results

---

## 🎯 Overview

### Research Question
**"Is LLM-based Evaluation Robust to Non-Semantic Changes?"**

This framework:
1. Uses multiple LLMs as "judges" to evaluate summary quality
2. Tests evaluations on original summaries AND their perturbed versions
3. Analyzes whether judges are influenced by non-semantic changes (formatting, style, etc.)
4. Provides statistical tests and comprehensive visualizations

### Key Features
- ✅ **6 LLM Judges**: GPT-4o-mini, Qwen3, Gemini, Gemma 3 (4B, 12B, 27B)
- ✅ **4 Perturbation Types**: Back-translation, paraphrasing, bullet points, lengthening
- ✅ **Robust Evaluation**: Automatic checkpointing, rate limit handling, resume capability
- ✅ **Comprehensive Analysis**: Statistical tests (t-tests, Cohen's d), visualizations, reports
- ✅ **Publication-Ready**: 300 DPI charts, proper model names, value labels

---

## 🚀 Quick Start

```bash
# 1. Setup environment
pip install -r requirements.txt

# 2. Configure API keys
python setup_env.py

# 3. Run evaluation
python role4_evaluate_perturbations_integrated.py --judge gpt-4o-mini
# Self-Evaluation (Optional) - By default, judges don't evaluate themselves. To enable:
python role4_evaluate_perturbations_integrated.py --judge gpt-4o-mini --allow_self_eval

# 4. Analyze results
python role4_analyze_perturbation_robustness.py --judge gpt-4o-mini
python role4_analyze_comprehensive.py --judge gpt-4o-mini


# 5. Length-based analysis
python role4_original_performance_analysis_by_length.py
python role4_perturbation_performance_analysis_by_length.py
# Analyze performance across document lengths for a specific judge
python role4_original_performance_analysis_by_length.py --judge gpt-4o-mini
python role4_perturbation_performance_analysis_by_length.py --judge gpt-4o-mini

# 6. Compare judges (optional)
python role4_compare_judges.py --judges gpt-4o-mini qwen3 gemini-2.5-flash
```

**For detailed instructions, see [EVALUATION_GUIDE.md](EVALUATION_GUIDE.md)**

---

## 📊 Project Structure

```
.
├── EVALUATION_GUIDE.md           # Complete evaluation guide ⭐
├── ANALYSIS_GUIDE.md             # Complete analysis guide ⭐
├── README.md                      # This file
├── requirements.txt               # Python dependencies
│
├── role4_evaluate_perturbations_integrated.py  # Main evaluation script
├── role4_analyze_perturbation_robustness.py    # Robustness analysis (statistical)
├── role4_analyze_comprehensive.py              # Comprehensive analysis (performance)
├── role4_compare_judges.py                     # Multi-judge comparison
├── role4_original_performance_analysis_by_length.py      # Length-based performance (Original)
├── role4_perturbation_performance_analysis_by_length.py  # Length-based performance (Perturbed)
│
├── api_rate_config.py            # API rate configuration
├── setup_env.py                  # API key setup helper
├── .env.example                  # Template for API keys
│
├── notebooks/                    # Jupyter notebooks
│   ├── assignment1_role1_v1_updated.ipynb
│   ├── assignment1_role1_v2_updated.ipynb
│   ├── assignment1_role1_v3.ipynb
│   ├── assignment1_role1_v4.ipynb
│   └── 532V_LLM_Eval_Gemini.ipynb
│
├── judgment/                     # Judge implementation
│   ├── judgment.py              # Judge class & prompts
│   └── main.py                  # Judge utilities
│
├── pertubation/                  # Perturbation generation
│   ├── main.py                  # Main perturbation script
│   ├── pipelines.py             # Perturbation pipelines
│   └── prompts.py               # Perturbation prompts
│
├── data/                         # Input data
│   ├── 30_docs_wiki_with_all_models_role1.csv
│   └── perturbations/           # Perturbation CSVs
│       ├── gpt-4o-mini_summary_perturbations.csv
│       ├── qwen3_summary_perturbations.csv
│       └── ...
│
└── evaluation_results/           # Output directory
    ├── judge_*_evaluations.csv  # Evaluation results
    ├── perturbation_robustness_analysis_*/  # Robustness analysis output
    ├── *_comprehensive_analysis/             # Comprehensive analysis output
    ├── evaluation_plots_by_length_original/  # Length-based original plots
    └── evaluation_plots_by_perturbation_length/ # Length-based perturbation plots
```

---

## 🔄 Workflow

### Step 1: Summary Generation - Role 1 (Angela)

- **Please refer to `summary_generation/assignment1_role1_v1_updated.ipynb` & `summary_generation/assignment1_role1_v2_updated.ipynb` for details** (`summary_generation/assignment1_role1_v1.ipynb` is now outdated)

**Process:**
1. Preprocessed the Wiki dataset and narrowed down to 30 documents
   - Output file: `30_docs_wiki_v2.csv`

2. System prompt for generating summary: 
   > "You are given a Wikipedia article. Your task is to write a factual summary of the article."

3. Used OpenAI's `gpt-4o-mini` to generate summaries of these documents (based on `full_text`)
   - **Note:** The used API Key is owned by the research lab - please do not distribute. If you call the API key, the activity can be seen on the owner's side. Use for this assignment's purpose only.

4. **[Updated by 260116]** Changed the max tokens to 1024 to prevent summary truncation
   - Updated notebooks:
     - `summary_generation/assignment1_role1_v1_updated.ipynb` (contains gpt-4o-mini)
     - `summary_generation/assignment1_role1_v2_updated.ipynb` (contains qwen3)
     - `summary_generation/assignment1_role1_v3.ipynb` (contains gemini)

5. **[The most up-to-date]** Completed running the Gemma models (4B, 12B, 27B) to generate summaries
   - See: `notebooks/assignment1_role1_v4.ipynb`

**Final Output:**
- **Most up-to-date CSV file:** `data/30_docs_wiki_with_all_models_role1.csv`
- Role 1 part is fully done
- This file should be used to continue tasks for Role 2 and onwards

---

### Step 2: Perturbation Generation - Role 3 (Sina & Mahdi)

**Implemented 4 perturbation pipelines** to transform the LLM-generated summaries from Role 1.

**Code Structure:**
All code is located in the `pertubation/` directory:
- `prompts.py`: Contains system and user prompt templates for each perturbation type
- `pipelines.py`: Implements the `PerturbationPipelines` class that manages all 4 perturbation methods
- `main.py`: Main script to process CSV files and apply perturbations to any model's summary column
- `debug_llm_call.py`: Debug utilities for testing LLM calls

**The 4 Perturbation Types:**

1. **Back Translation**: English → French → English translation to introduce natural paraphrasing
2. **Paraphrasing**: Direct paraphrasing using different words and sentence structures while preserving meaning
3. **Bullet Points**: Converting prose summaries into structured bullet-point format
4. **Lengthened**: Artificially expanding concise summaries into longer, more elaborate versions

**Technical Details:**
- Model Used: OpenAI's `gpt-oss-20b` via HuggingFace Transformers
- Output Format: JSON responses with extraction logic to handle various model output formats

**How to Run:**
```bash
python pertubation/main.py --target_column [column_name]
```
Where `[column_name]` is the summary column to perturb (e.g., `gpt-4o-mini_summary`, `qwen3_summary`, etc.)

**Output:**
- Results are saved in `data/perturbations/` directory
- Each model's perturbations are saved as `{model_name}_summary_perturbations.csv`
- The output CSV includes 4 new columns for each original summary column:
  - `{column}_back_translated`
  - `{column}_paraphrased`
  - `{column}_bullet_points`
  - `{column}_lengthened`

**Generated Files:**
- `gemini-2.5-flash_summary_perturbations.csv`
- `gemma3_12b_summary_perturbations.csv`
- `gemma3_27b_summary_perturbations.csv`
- `gemma3_4b_summary_perturbations.csv`
- `gpt-4o-mini_summary_perturbations.csv`
- `qwen3_summary_perturbations.csv`

**Key Point:** These are non-semantic changes - meaning should be preserved, but presentation changes.

---

### Step 3: LLM-as-a-Judge Implementation - Role 2 (Ali & Hamid)

**Implemented the judge evaluation system** to enable LLMs to evaluate summary quality.

**Code Structure:**
All code is located in the `judgment/` directory:
- `judgment.py`: Core `Judge` class implementing LLM-as-a-judge with:
  - Pydantic models for structured output (`JudgeResult`)
  - System instructions and prompts for evaluation
  - API integration for OpenAI, OpenRouter, and Gemini
  - Retry logic and error handling
  - JSON parsing with fallback strategies
- `main.py`: Utilities and helper functions for judgment

**Evaluation Criteria:**
Each summary is evaluated on a **1-5 scale**:
1. **Factual Consistency** - Accuracy vs source document
2. **Clarity** - Readability and understandability  
3. **Keypoints Coverage** - Completeness of key information (WHO, WHAT, WHERE, WHEN, WHY)
4. **Overall Score** - Overall quality assessment

Plus:
- **Hallucination Flags** - List of unsupported claims
- **Missing Key Points** - List of important omissions
- **Explanation** - 3-6 sentences with concrete justification

**Technical Implementation:**
- Uses Pydantic for structured output validation
- Implements provider-specific API calls (OpenAI, OpenRouter, Gemini)
- Includes robust JSON extraction and parsing
- Handles model-specific requirements (e.g., Gemma 3 system instruction handling)
- Implements retry logic with exponential backoff

---

### Step 4: Evaluation & Analysis - Role 4 (Ali)

**Run evaluations using the LLM judges and analyze results.**

#### 4a. Run Evaluations

**Use 6 LLM judges to evaluate summaries:**

```bash
# Evaluate with each judge
python role4_evaluate_perturbations_integrated.py --judge gpt-4o-mini
python role4_evaluate_perturbations_integrated.py --judge qwen3
python role4_evaluate_perturbations_integrated.py --judge gemini-2.5-flash
python role4_evaluate_perturbations_integrated.py --judge gemma3_27b
python role4_evaluate_perturbations_integrated.py --judge gemma3_12b
python role4_evaluate_perturbations_integrated.py --judge gemma3_4b
```

**See [EVALUATION_GUIDE.md](EVALUATION_GUIDE.md) for detailed instructions**

#### 4b. Analyze Results

**Run analysis scripts for each judge:**

```bash
# Statistical robustness analysis
python role4_analyze_perturbation_robustness.py --judge gpt-4o-mini

# Comprehensive performance analysis
python role4_analyze_comprehensive.py --judge gpt-4o-mini

# Compare multiple judges (optional)
python role4_compare_judges.py --judges gpt-4o-mini qwen3 gemini-2.5-flash
```

**See [ANALYSIS_GUIDE.md](ANALYSIS_GUIDE.md) for detailed instructions**

---

## 📈 Output

### Evaluation Results

**CSV files** with judge evaluations:
```
evaluation_results/judge_{judge}_evaluations.csv
```

**Columns:** `title`, `model`, `perturbation`, `overall_score`, `factual_consistency`, `clarity`, `keypoints_coverage`, `hallucination_flags`, `missing_key_points`, `explanation`

### Analysis Results

**Three types of analysis output:**

1. **Robustness Analysis** (10 PNGs + 3 CSVs + Report)
   - Statistical tests (p-values, Cohen's d)
   - Original vs Perturbed comparison
   - Model robustness rankings

2. **Comprehensive Analysis** (Multiple PNGs + 4 CSVs + Report)
   - Score distributions
   - Hallucination detection
   - Missing points analysis
   - Per-model detailed breakdowns

3. **Judge Comparison** (1 PNG)
   - Side-by-side judge comparison
   - Original vs Perturbed scores across all models
   - Inter-judge agreement visualization

---

## 🔧 Configuration

### API Keys

Required in `.env`:
```bash
OPENAI_API_KEY=REMOVED_API_KEY...              # For GPT-4o-mini
OPENROUTER_API_KEY=REMOVED_API_KEYor-v1-...    # For Qwen3 & Gemma models
GEMINI_API_KEY=...                 # For Gemini 2.5 Flash
```

**Setup:** `python setup_env.py` or copy `.env.example` to `.env`

### Rate Limits

Configured in `api_rate_config.py`:
- **gpt-4o-mini**: 1.0s delay (60 req/min) - Fast
- **qwen3**: 2.0s delay (30 req/min) - Moderate
- **gemini-2.5-flash**: 4.5s delay (13.3 req/min) - Conservative
- **gemma models**: 7.0s delay (8.6 req/min) - Slow (free tier)

---

## 📊 Evaluation Metrics

Each summary is scored on a **1-5 scale**:

1. **Factual Consistency** - Accuracy vs source document
2. **Clarity** - Readability and understandability
3. **Keypoints Coverage** - Completeness of key information
4. **Overall Score** - Overall quality assessment

Plus:
- **Hallucination Flags** - Unsupported claims detected
- **Missing Key Points** - Important omissions identified
- **Explanation** - Judge's justification

---

## 🎯 Research Value

This framework enables analysis of:
- **Judge Robustness**: Are LLM judges affected by formatting?
- **Summary Quality**: Which model generates best summaries?
- **Perturbation Impact**: Which changes affect scores most?
- **Judge Agreement**: Do different judges agree?
- **Model Consistency**: Are some models more robust than others?

---

## 📖 Getting Help

1. **Evaluation questions** → See `EVALUATION_GUIDE.md`
2. **Analysis questions** → See `ANALYSIS_GUIDE.md`
3. **API issues** → Review `api_rate_config.py`

---

## 🚀 Quick Commands

```bash
# Setup
pip install -r requirements.txt
python setup_env.py

# Evaluation (fast judge)
python role4_evaluate_perturbations_integrated.py --judge gpt-4o-mini

# Analysis (all scripts)
python role4_analyze_perturbation_robustness.py --judge gpt-4o-mini
python role4_analyze_comprehensive.py --judge gpt-4o-mini
python role4_compare_judges.py --judges gpt-4o-mini qwen3 gemini-2.5-flash

# View results
ls evaluation_results/
cat evaluation_results/perturbation_robustness_analysis_gpt-4o-mini/ROBUSTNESS_REPORT.md
cat evaluation_results/gpt-4o-mini_comprehensive_analysis/ANALYSIS_REPORT.md
open evaluation_results/judges_comparison_all.png
```

---

## 📝 License & Attribution

This project was developed for NLP Commonsense course assignment.

**Contributors:**
- **Role 1** (Summary Generation): Angela
- **Role 2** (LLM-as-a-Judge Implementation): Ali & Hamid
- **Role 3** (Perturbation Generation): Sina & Mahdi
- **Role 4** (Evaluation & Analysis): Ali

---

**For complete documentation, see:**
- 📘 **[EVALUATION_GUIDE.md](EVALUATION_GUIDE.md)**
- 📊 **[ANALYSIS_GUIDE.md](ANALYSIS_GUIDE.md)**

---

**Last Updated:** 2026-01-20
