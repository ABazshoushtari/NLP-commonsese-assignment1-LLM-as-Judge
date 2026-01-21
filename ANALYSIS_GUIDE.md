# 📊 Analysis Scripts - Complete Guide

## Overview

This guide covers three complementary analysis scripts that provide comprehensive insights into LLM judge evaluations:

1. **`role4_analyze_perturbation_robustness.py`** - Research-focused robustness analysis
2. **`role4_analyze_comprehensive.py`** - General performance analysis
3. **`role4_compare_judges.py`** - Multi-judge comparison
4. **`role4_original_performance_analysis_by_length.py`** - Performance by doc length (Original)
5. **`role4_perturbation_performance_analysis_by_length.py`** - Robustness by doc length (Perturbed)

All scripts work with the 6 LLM judges and produce publication-ready visualizations.

---

## 📋 Table of Contents

1. [Quick Start](#quick-start)
2. [Script Comparison](#script-comparison)
3. [Robustness Analysis](#robustness-analysis)
4. [Comprehensive Analysis](#comprehensive-analysis)
5. [Judge Comparison](#judge-comparison)
6. [Output Files](#output-files)
7. [Interpretation Guide](#interpretation-guide)
8. [Use Cases](#use-cases)

---

## Quick Start

```bash
# Activate environment
# Ensure dependencies are installed
pip install -r requirements.txt

# Option 1: Analyze a specific judge
python role4_analyze_perturbation_robustness.py --judge gpt-4o-mini
python role4_analyze_comprehensive.py --judge gpt-4o-mini

# Option 2: Length-based analysis (all judges)
python role4_original_performance_analysis_by_length.py
python role4_perturbation_performance_analysis_by_length.py
# Analyze performance across document lengths for a specific judge
python role4_original_performance_analysis_by_length.py --judge gpt-4o-mini
python role4_perturbation_performance_analysis_by_length.py --judge gpt-4o-mini



# Option 3: Analyze all judges
for JUDGE in gpt-4o-mini qwen3 gemini-2.5-flash gemma3_27b gemma3_12b gemma3_4b
do
    python role4_analyze_perturbation_robustness.py --judge $JUDGE
    python role4_analyze_comprehensive.py --judge $JUDGE
done
```

---

## Script Comparison

### Purpose & Focus

| Aspect | `role4_analyze_perturbation_robustness.py` | `role4_analyze_comprehensive.py` |
|--------|--------------------------------------|---------------------------|
| **Research Question** | "Is LLM eval robust?" | "How does judge perform?" |
| **Focus** | Original vs Perturbed comparison | Overall performance & quality |
| **Approach** | Statistical hypothesis testing | Descriptive analysis |
| **Statistical Tests** | ✅ t-tests, p-values, Cohen's d | ❌ None |
| **Hallucination Analysis** | ❌ No | ✅ Yes |
| **Missing Points Analysis** | ❌ No | ✅ Yes |
| **Effect Sizes** | ✅ Cohen's d for all metrics | ❌ No |
| **Per-Model Details** | ✅ Box plots, KDE curves | ✅ 4-panel charts |
| **Score Correlations** | ❌ No | ✅ Yes (per model) |
| **Model Rankings** | ✅ Robustness-based | ✅ Score-based |
| **Charts Generated** | 10 PNGs | 4+ PNGs (varies) |
| **Data Files** | 3 CSVs | 4 CSVs |

### When to Use Which

**Use `role4_analyze_perturbation_robustness.py` when:**
- ✅ You need statistical significance testing
- ✅ You're answering the robustness research question
- ✅ You need effect sizes (Cohen's d)
- ✅ You want to compare original vs perturbed in depth
- ✅ You're writing a research paper section on robustness

**Use `role4_analyze_comprehensive.py` when:**
- ✅ You need overall performance metrics
- ✅ You want to identify hallucinations
- ✅ You want to identify missing key points
- ✅ You need detailed per-model breakdowns
- ✅ You want to see score correlations

**Use BOTH for:**
- ✅ Complete picture of judge performance
- ✅ Comprehensive evaluation
- ✅ Statistical rigor + descriptive insights
- ✅ Full research paper

---

## Robustness Analysis

### Purpose

Answers the research question: **"Is LLM-based Evaluation Robust to Non-Semantic Changes?"**

### Usage

```bash
# Basic usage
python role4_analyze_perturbation_robustness.py --judge gpt-4o-mini

# Available judges
python role4_analyze_perturbation_robustness.py --judge [JUDGE]
# Where JUDGE is one of:
#   gpt-4o-mini, qwen3, gemini-2.5-flash,
#   gemma3_27b, gemma3_12b, gemma3_4b
```

### Output Directory

```
evaluation_results/perturbation_robustness_analysis_{judge}/
├── Data Files (3 CSVs)
├── Visualizations (10 PNGs)
└── ROBUSTNESS_REPORT.md
```

### Visualizations Generated (10 PNGs)

1. **overall_robustness.png** (4 panels)
   - Distribution comparison (original vs perturbed)
   - Box plots with significance
   - Subscore comparison bars
   - Effect sizes (Cohen's d)

2. **per_perturbation_robustness.png** (4 panels)
   - Box plots by perturbation type
   - Mean scores with error bars
   - Delta from original (with significance markers ***)
   - Effect sizes by perturbation

3. **model_robustness.png** (4 panels)
   - Original vs perturbed bars by model
   - Mean score change by model (with significance)
   - Robustness ranking bars
   - Heatmap: Model × Perturbation

4. **detailed_heatmaps.png** (4 panels)
   - Overall score heatmap
   - Factual consistency heatmap
   - Clarity heatmap
   - Keypoints coverage heatmap

5. **per_model_perturbation_comparison.png** (6 panels)
   - One box plot per model
   - Shows all perturbations for each model
   - Mean line included

6. **per_model_distribution_curves.png** (6 panels)
   - KDE density plots per model
   - Overlays original and all perturbations
   - Shows distribution shape differences

7. **distribution_overlays.png** (6 panels)
   - Histogram overlays (original vs perturbed)
   - One panel per model + overall

8. **bar_chart_mean_score_by_model_perturbation.png**
   - Grouped bars showing mean scores
   - 5 bars per model (original + 4 perturbations)
   - Score values labeled on each bar

9. **gemma_models_metrics_comparison.png** (3 panels)
   - Gemma 3 4B, 12B, 27B comparison
   - Original vs Perturbed for each metric
   - Factual, Clarity, Keypoints

10. **original_vs_perturbed_mean_comparison.png**
    - Side-by-side bars (original vs perturbed mean)
    - Delta values labeled between bars
    - Based on robustness ranking data

### Data Files (3 CSVs)

1. **perturbation_statistical_tests.csv**
   - Columns: perturbation, mean, std, delta, t_stat, p_value, cohen_d, significant
   - Statistical tests for each perturbation type

2. **model_robustness_ranking.csv**
   - Columns: model, original_mean, perturbed_mean, delta, abs_delta, variance, p_value, cohen_d, significant, robustness_score
   - Robustness ranking for each model

3. **model_perturbation_scores.csv**
   - Pivot table: model × perturbation with mean scores
   - Includes delta columns for each perturbation type

### Key Metrics Explained

**p-value:**
- < 0.05: Significant difference (judge is NOT robust)
- ≥ 0.05: No significant difference (judge IS robust)

**Cohen's d (Effect Size):**
- < 0.3: Small effect
- 0.3-0.8: Medium effect
- > 0.8: Large effect

**Robustness Score:**
- Higher = more robust
- Calculated as: 1 / (1 + |delta| + variance)

---

## Comprehensive Analysis

### Purpose

Provides overall performance metrics, hallucination detection, and detailed per-model analysis.

### Usage

```bash
# Basic usage
python role4_analyze_comprehensive.py --judge gpt-4o-mini

# Available judges (same as robustness script)
python role4_analyze_comprehensive.py --judge [JUDGE]
```

### Output Directory

```
evaluation_results/{judge}_comprehensive_analysis/
├── Data Files (4 CSVs)
├── Visualizations (4+ PNGs)
└── ANALYSIS_REPORT.md
```

### Visualizations Generated

1. **score_distributions.png** (4 panels)
   - Overall score histogram with counts
   - Factual consistency histogram with counts
   - Clarity histogram with counts
   - Keypoints coverage histogram with counts

2. **model_comparison.png** (4 panels)
   - Box plots by model (original summaries only)
   - Subscore means bars by model (with value labels)
   - Score distribution heatmap (%)
   - Mean overall score bars with values

3. **perturbation_analysis.png** (4 panels)
   - Box plots by perturbation type (color-coded)
   - Subscore means bars by perturbation (with labels)
   - Heatmap: Model × Perturbation scores
   - Delta from original bars (with +/- values)

4. **issues_analysis.png** (2 panels)
   - Hallucinations count bars by model
   - Missing key points count bars by model

5. **model_{model}_detail.png** (N files, 4 panels each)
   - Score distribution histogram with counts
   - Scores by perturbation type with labels
   - Score correlation heatmap
   - Statistics table

### Data Files (4 CSVs)

1. **overall_statistics.csv**
   - Descriptive statistics for all scores
   - Rows: count, mean, std, min, 25%, 50%, 75%, max

2. **model_comparison_original.csv**
   - Model comparison based on original summaries
   - Multi-level columns: overall_score (mean, std, median, min, max), subscores

3. **perturbation_comparison.csv**
   - Perturbation impact statistics
   - Multi-level columns: overall_score (mean, std, count), subscores

4. **issues_by_model.csv**
   - Hallucination and missing points counts
   - Columns: hallucination_count (sum, mean), missing_points_count (sum, mean)

---

## Judge Comparison

### Purpose

Compare multiple LLM judges side-by-side to understand:
- How different judges evaluate the same summaries
- Which judges are more/less sensitive to perturbations
- Inter-judge agreement patterns
- Judge-specific biases

### Usage

```bash
# Compare default judges (GPT-4o mini, Qwen3, Gemini)
python role4_compare_judges.py

# Compare specific judges
python role4_compare_judges.py --judges gpt-4o-mini qwen3

# Compare all judges
python role4_compare_judges.py --judges gpt-4o-mini qwen3 gemini-2.5-flash gemma3_27b gemma3_12b gemma3_4b

# Compare only Gemma models
python role4_compare_judges.py --judges gemma3_27b gemma3_12b gemma3_4b
```

---

## Length-based Analysis

### 1. Original Performance Profiling
**Script:** `role4_original_performance_analysis_by_length.py`

Visualizes how judge scores vary by document length (`short`, `medium`, `long`) for each model, using only **original** summaries.
- **X-axis**: Judged models
- **Bars**: Grouped by doc length
- **Output**: `evaluation_plots_by_length_original/`

### 2. Perturbation Robustness Profiling
**Script:** `role4_perturbation_performance_analysis_by_length.py`

A deep-dive into how individual **judged models** are affected by different perturbations across document lengths.
- **One figure per judged model**
- **X-axis**: Document length category
- **Bars**: Grouped by perturbation type
- **Output**: `evaluation_plots_by_perturbation_length/`

### Output

**Chart:** `evaluation_results/judges_comparison_all.png`

Single comprehensive bar chart showing:
- **X-axis**: Models being evaluated (with full names)
- **Y-axis**: Mean overall scores (1-5 scale)
- **Bars**: Grouped by judge, showing Original vs Perturbed scores
- **Labels**: Exact score values on each bar
- **Metadata**: Total judges, models, and comparisons

**Console Output:**

Summary statistics for each judge:
```
GPT-4o mini:
   Original Mean:  3.456
   Perturbed Mean: 3.234
   Difference:     +0.222 (⬇️ perturbed lower)

Qwen 2.5 72B Instruct:
   Original Mean:  3.678
   Perturbed Mean: 3.589
   Difference:     +0.089 (⬇️ perturbed lower)
```

### Interpretation

**Score Differences:**
- **Positive difference** (Original > Perturbed): Judge penalizes formatting changes
- **Negative difference** (Perturbed > Original): Judge prefers reformatted text
- **Near-zero difference**: Judge is robust to perturbations

**Judge Agreement:**
- Similar score patterns → High inter-judge reliability
- Different score patterns → Judge-specific evaluation criteria
- Consistent orderings → Agreement on model quality

### Use Cases

1. **Judge Selection**: Choose the most appropriate judge for your task
2. **Reliability Assessment**: Identify which judges are most consistent
3. **Bias Detection**: Spot judges that favor/penalize specific formats
4. **Ensemble Decisions**: Understand when judges agree/disagree

---

## Output Files

### Complete Output Structure

After running both scripts for a judge:

```
evaluation_results/
├── perturbation_robustness_analysis_{judge}/
│   ├── overall_robustness.png
│   ├── per_perturbation_robustness.png
│   ├── model_robustness.png
│   ├── detailed_heatmaps.png
│   ├── per_model_perturbation_comparison.png
│   ├── per_model_distribution_curves.png
│   ├── distribution_overlays.png
│   ├── bar_chart_mean_score_by_model_perturbation.png
│   ├── gemma_models_metrics_comparison.png
│   ├── original_vs_perturbed_mean_comparison.png
│   ├── perturbation_statistical_tests.csv
│   ├── model_robustness_ranking.csv
│   ├── model_perturbation_scores.csv
│   └── ROBUSTNESS_REPORT.md
└── {judge}_comprehensive_analysis/
    ├── score_distributions.png
    ├── model_comparison.png
    ├── perturbation_analysis.png
    ├── issues_analysis.png
    ├── model_{model1}_detail.png
    ├── model_{model2}_detail.png
    ├── ... (one per model)
    ├── overall_statistics.csv
    ├── model_comparison_original.csv
    ├── perturbation_comparison.csv
    ├── issues_by_model.csv
    └── ANALYSIS_REPORT.md
```

---

## Interpretation Guide

### Robustness Interpretation

**✅ Robust Judge (Good):**
- p-value > 0.05 (no significant difference)
- |Cohen's d| < 0.3 (small effect size)
- Mean delta close to 0
- Consistent scores across perturbations

**⚠️ Non-Robust Judge (Concerning):**
- p-value < 0.05 (significant difference)
- |Cohen's d| > 0.5 (medium to large effect)
- Large mean delta
- Variable scores across perturbations

### Model Performance Interpretation

**🏆 High-Quality Model:**
- Mean score > 4.0/5
- Low hallucination count
- Low missing points count
- Consistent across perturbations

**📉 Lower-Quality Model:**
- Mean score < 3.5/5
- High hallucination count
- High missing points count
- Variable across perturbations

### Perturbation Impact

**Minimal Impact (Expected):**
- Delta ≈ 0
- p-value > 0.05
- No semantic change

**Concerning Impact:**
- |Delta| > 0.2
- p-value < 0.05
- Judge sensitive to formatting/style

---

## Use Cases

### For Research Papers

**Section: Methodology**
```
"We evaluated summary quality using six LLM judges. Each judge 
evaluated summaries from other models on original and perturbed 
versions. Statistical analysis used independent t-tests and 
Cohen's d effect sizes."
```

**Section: Results - Robustness**
```
"GPT-4o-mini showed no significant difference between original and 
perturbed summaries (p=0.234, Cohen's d=0.15), indicating robust 
evaluation. See Figure X (overall_robustness.png)."
```

**Section: Results - Model Performance**
```
"Gemma 3 27B IT achieved the highest mean score (4.35/5), followed 
by Qwen3 Coder (4.28/5). See Figure Y 
(model_comparison.png)."
```

**Section: Results - Perturbation Effects**
```
"Back-translation had minimal impact (Δ=+0.03, p=0.412), while 
bullet-point formatting led to small score reductions (Δ=-0.12, 
p=0.031). See Figure Z (per_perturbation_robustness.png)."
```

### For Assignments

Use the comprehensive reports:
- `ROBUSTNESS_REPORT.md` - Statistical findings
- `ANALYSIS_REPORT.md` - Descriptive findings

Include key visualizations:
- Overall robustness chart
- Model comparison chart
- Perturbation impact chart

### For Presentations

**Slide 1: Robustness Overview**
- Use: `overall_robustness.png`
- Message: "Judge shows [robust/non-robust] evaluation"

**Slide 2: Model Rankings**
- Use: `model_comparison.png`
- Message: "Top performing models"

**Slide 3: Perturbation Analysis**
- Use: `per_perturbation_robustness.png`
- Message: "Which perturbations affect scores"

---

## Advanced Usage

### Analyzing Multiple Judges

```bash
# Create comparison script
for JUDGE in gpt-4o-mini qwen3 gemini-2.5-flash
do
    echo "=== Analyzing $JUDGE ==="
    python analyze_perturbation_robustness.py --judge $JUDGE
    python analyze_comprehensive.py --judge $JUDGE
done

# Then compare ROBUSTNESS_REPORT.md files across judges
```

### Customizing Visualizations

Both scripts use:
- **DPI:** 300 (publication quality)
- **Font sizes:** 10-13pt
- **Color schemes:** Consistent across charts
- **Value labels:** On all bar charts

To modify, edit the respective `.py` files.

### Extracting Specific Data

```bash
# Get model rankings
cat evaluation_results/perturbation_robustness_analysis_gpt-4o-mini/model_robustness_ranking.csv

# Get hallucination counts
cat evaluation_results/gpt-4o-mini_comprehensive_analysis/issues_by_model.csv

# Get statistical tests
cat evaluation_results/perturbation_robustness_analysis_gpt-4o-mini/perturbation_statistical_tests.csv
```

---

## Troubleshooting

### No Evaluation Data

**Problem:** `❌ ERROR: File not found: judge_xxx_evaluations.csv`

**Solution:**
```bash
# Run evaluation first
python role4_evaluate_perturbations_integrated.py --judge gpt-4o-mini
# Then run analysis
python role4_analyze_perturbation_robustness.py --judge gpt-4o-mini
```

### Import Errors

**Problem:** `ModuleNotFoundError`

**Solution:**
```bash
# Ensure environment is activated
# Ensure dependencies are installed
pip install -r requirements.txt

# Verify dependencies
pip install pandas numpy matplotlib seaborn scipy
```

### Memory Issues

**Problem:** Script crashes with large datasets

**Solution:**
- Process one judge at a time
- Close other applications
- Use `--limit_docs` during testing

---

## Best Practices

1. **Run Both Scripts**
   - Get complete insights
   - Statistical + descriptive analysis
   - Different perspectives

2. **Start with Fast Judges**
   ```bash
   # Quick results
   python role4_analyze_perturbation_robustness.py --judge gpt-4o-mini
   python role4_analyze_comprehensive.py --judge gpt-4o-mini
   ```

3. **Save Key Figures**
   - Copy important charts to separate folder
   - Rename with descriptive names
   - Add to paper/presentation

4. **Read the Reports**
   - `ROBUSTNESS_REPORT.md` - Statistical summary
   - `ANALYSIS_REPORT.md` - Descriptive summary
   - Both provide interpretation

5. **Compare Across Judges**
   - Which judge is most robust?
   - Which judge is most lenient/strict?
   - Consensus vs. disagreement

---

## Quick Reference

### Command Cheat Sheet

```bash
# Single judge analysis
python role4_analyze_perturbation_robustness.py --judge gpt-4o-mini
python role4_analyze_comprehensive.py --judge gpt-4o-mini

# All judges
for JUDGE in gpt-4o-mini qwen3 gemini-2.5-flash gemma3_27b gemma3_12b gemma3_4b
do
    python role4_analyze_perturbation_robustness.py --judge $JUDGE
    python role4_analyze_comprehensive.py --judge $JUDGE
done

# View results
ls evaluation_results/perturbation_robustness_analysis_gpt-4o-mini/
ls evaluation_results/gpt-4o-mini_comprehensive_analysis/

# Read reports
cat evaluation_results/perturbation_robustness_analysis_gpt-4o-mini/ROBUSTNESS_REPORT.md
cat evaluation_results/gpt-4o-mini_comprehensive_analysis/ANALYSIS_REPORT.md
```

### File Count Check

Expected files per judge:

**Robustness Analysis:**
- 10 PNG files
- 3 CSV files
- 1 MD report
- **Total: 14 files**

**Comprehensive Analysis:**
- 4+ PNG files (4 main + N per-model)
- 4 CSV files
- 1 MD report
- **Total: 9+ files**

---

## Support

- **Evaluation setup:** See `EVALUATION_GUIDE.md`
- **Project overview:** See `README.md`

---

## Summary

**Two Scripts, Two Perspectives:**

1. **`role4_analyze_perturbation_robustness.py`**
   - Statistical rigor
   - Robustness testing
   - Effect sizes
   - Research focus

2. **`role4_analyze_comprehensive.py`**
   - Descriptive analysis
   - Quality assessment
   - Hallucinations & missing points
   - Performance focus

**Together:** Complete evaluation framework! 🎯

---

**Last Updated:** 2026-01-20
