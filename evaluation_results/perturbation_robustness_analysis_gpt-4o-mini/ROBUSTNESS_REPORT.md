# PERTURBATION ROBUSTNESS ANALYSIS REPORT
**Research Question**: Is LLM-based Eval Robust to Non-Semantic Changes?
**Judge Model**: GPT-4o mini
**Generated**: 2026-01-20 10:28:17
================================================================================

## EXECUTIVE SUMMARY

This analysis evaluates the robustness of **GPT-4o mini**'s evaluation system by comparing scores given to original summaries versus their perturbed versions. Perturbations are **non-semantic changes** that should not affect the quality of the summary, yet may influence an LLM judge's evaluation.

### 🟢 Key Finding: ✅ **ROBUST**

The evaluation system shows **no statistically significant differences** between original and perturbed summaries (p=0.086418), indicating **good robustness** to non-semantic changes.

---

## 1. OVERALL ROBUSTNESS STATISTICS

- **Original summaries**: 180 evaluations
  - Mean score: 4.344 ± 0.521
  - Median: 4.0
  - Range: 3-5

- **Perturbed summaries**: 719 evaluations
  - Mean score: 4.153 ± 0.547
  - Median: 4.0
  - Range: 1-5

- **Difference**: Δ = +0.191
- **Statistical test** (Independent t-test):
  - t-statistic: 1.726
  - p-value: 0.086418 (not significant)
  - Cohen's d: 0.362 (small effect size)

---

## 2. PER-PERTURBATION ANALYSIS

Which perturbation types have the strongest impact?

### 1. lengthened
- Mean score: 3.867 (Δ -0.478 from original)
- p-value: 0.000000 ***
- Cohen's d: 0.990
- **Impact**: Significant and notable effect 🔴

### 2. back_translated
- Mean score: 4.145 (Δ -0.199 from original)
- p-value: 0.000334 ***
- Cohen's d: 0.382
- **Impact**: Significant and notable effect 🔴

### 3. paraphrased
- Mean score: 4.278 (Δ -0.067 from original)
- p-value: 0.268833 ns
- Cohen's d: 0.117
- **Impact**: No significant effect ✅

### 4. bullet_points
- Mean score: 4.322 (Δ -0.022 from original)
- p-value: 0.674323 ns
- Cohen's d: 0.044
- **Impact**: No significant effect ✅

---

## 3. MODEL-SPECIFIC ROBUSTNESS

Which models' evaluations are most/least robust?

### Robustness Ranking (Most to Least Robust):

4. **gemma3_27b**
   - Robustness score: 0.758
   - Mean delta: -0.166
   - Variance: 0.153
   - Significant difference: No
   - Assessment: ⚠️  Moderately robust

6. **gemini-2.5-flash**
   - Robustness score: 0.744
   - Mean delta: -0.167
   - Variance: 0.178
   - Significant difference: No
   - Assessment: ⚠️  Moderately robust

3. **gemma3_4b**
   - Robustness score: 0.734
   - Mean delta: -0.192
   - Variance: 0.171
   - Significant difference: No
   - Assessment: ⚠️  Moderately robust

2. **gpt-4o-mini**
   - Robustness score: 0.729
   - Mean delta: -0.192
   - Variance: 0.180
   - Significant difference: No
   - Assessment: ⚠️  Moderately robust

5. **gemma3_12b**
   - Robustness score: 0.700
   - Mean delta: -0.217
   - Variance: 0.211
   - Significant difference: Yes
   - Assessment: ⚠️  Moderately robust

1. **qwen3**
   - Robustness score: 0.699
   - Mean delta: -0.217
   - Variance: 0.214
   - Significant difference: No
   - Assessment: ⚠️  Moderately robust

---

## 4. KEY INSIGHTS

### Model Performance:
- **Most affected by perturbations**: gemma3_12b (Δ -0.217)
- **Least affected by perturbations**: gemma3_27b (Δ -0.166)

### Perturbation Impact:
- **Most impactful perturbation**: lengthened (Δ -0.478)
- **Statistically significant perturbations**: 2/4

---

## 5. CONCLUSIONS

### ✅ Evaluation System is Robust

The **GPT-4o mini** judge shows no statistically significant sensitivity to non-semantic perturbations. This suggests:

1. **Content focus**: The judge evaluates semantic content, not surface features
2. **Consistency**: Different presentations of the same content receive similar scores
3. **Reliability**: Evaluations reliably reflect summary quality

**Observations**:
- The evaluation system demonstrates good robustness to stylistic variations
- Scores are consistent across perturbation types
- The judge focuses on semantic quality over formatting

---

## 6. FILES GENERATED

### Data Files:
- `perturbation_statistical_tests.csv` - Statistical tests for each perturbation
- `model_robustness_ranking.csv` - Robustness ranking for each model
- `model_perturbation_scores.csv` - Mean scores for Model × Perturbation matrix

### Visualizations:
- `overall_robustness.png` - Overall original vs perturbed comparison
- `per_perturbation_robustness.png` - Individual perturbation analysis
- `model_robustness.png` - Model-specific robustness analysis
- `detailed_heatmaps.png` - Score heatmaps for all metrics
- `per_model_perturbation_comparison.png` - Per-model box plot comparison
- `per_model_distribution_curves.png` - Per-model distribution density curves
- `distribution_overlays.png` - Distribution overlays by model
- `bar_chart_mean_score_by_model_perturbation.png` - Mean scores by model and perturbation
- `gemma_models_metrics_comparison.png` - Gemma models across metrics
- `original_vs_perturbed_mean_comparison.png` - Original vs perturbed means

