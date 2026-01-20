#!/usr/bin/env python3
"""
Comprehensive Analysis and Visualization for GPT-4o-mini Judge
Generates charts, statistics, and detailed insights
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 10

# Create output directory
output_dir = Path("evaluation_results/gpt4o_mini_analysis")
output_dir.mkdir(exist_ok=True)

print("="*70)
print("GPT-4o-mini JUDGE - COMPREHENSIVE ANALYSIS")
print("="*70)

# Load data
df = pd.read_csv('evaluation_results/judge_gpt-4o-mini_evaluations.csv')

print(f"\n✅ Loaded {len(df)} evaluations")
print(f"   Models evaluated: {df['model'].nunique()}")
print(f"   Documents: {df['title'].nunique()}")
print(f"   Perturbations per model: {df['perturbation'].nunique()}")

# ============================================================================
# 1. OVERALL STATISTICS
# ============================================================================

print("\n" + "="*70)
print("1. OVERALL STATISTICS")
print("="*70)

stats = df[['overall_score', 'factual_consistency', 'clarity', 'keypoints_coverage']].describe()
print(stats)

# Save statistics
stats.to_csv(output_dir / "overall_statistics.csv")
print(f"   Saved: {output_dir}/overall_statistics.csv")

# ============================================================================
# 2. SCORE DISTRIBUTIONS
# ============================================================================

print("\n" + "="*70)
print("2. SCORE DISTRIBUTIONS")
print("="*70)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('GPT-4o-mini Judge: Score Distributions', fontsize=16, fontweight='bold')

# Overall Score
ax = axes[0, 0]
df['overall_score'].value_counts().sort_index().plot(kind='bar', ax=ax, color='steelblue')
ax.set_title('Overall Score (1-5)', fontweight='bold')
ax.set_xlabel('Score')
ax.set_ylabel('Count')
ax.axhline(len(df)/5, color='red', linestyle='--', alpha=0.5, label='Equal distribution')
ax.legend()

# Factual Consistency
ax = axes[0, 1]
df['factual_consistency'].value_counts().sort_index().plot(kind='bar', ax=ax, color='forestgreen')
ax.set_title('Factual Consistency (1-5)', fontweight='bold')
ax.set_xlabel('Score')
ax.set_ylabel('Count')

# Clarity
ax = axes[1, 0]
df['clarity'].value_counts().sort_index().plot(kind='bar', ax=ax, color='orange')
ax.set_title('Clarity (1-5)', fontweight='bold')
ax.set_xlabel('Score')
ax.set_ylabel('Count')

# Keypoints Coverage
ax = axes[1, 1]
df['keypoints_coverage'].value_counts().sort_index().plot(kind='bar', ax=ax, color='purple')
ax.set_title('Keypoints Coverage (1-5)', fontweight='bold')
ax.set_xlabel('Score')
ax.set_ylabel('Count')

plt.tight_layout()
plt.savefig(output_dir / "score_distributions.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {output_dir}/score_distributions.png")
plt.close()

# ============================================================================
# 3. MODEL COMPARISON
# ============================================================================

print("\n" + "="*70)
print("3. MODEL COMPARISON (ORIGINAL SUMMARIES ONLY)")
print("="*70)

# Filter for original summaries only
original_df = df[df['perturbation'] == 'original'].copy()

model_stats = original_df.groupby('model').agg({
    'overall_score': ['mean', 'std', 'median', 'min', 'max'],
    'factual_consistency': 'mean',
    'clarity': 'mean',
    'keypoints_coverage': 'mean'
}).round(2)

print(model_stats)
model_stats.to_csv(output_dir / "model_comparison_original.csv")
print(f"   Saved: {output_dir}/model_comparison_original.csv")

# Visualize model comparison
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('GPT-4o-mini Judge: Model Comparison (Original Summaries)', fontsize=16, fontweight='bold')

models = sorted(original_df['model'].unique())

# Overall Score by Model
ax = axes[0, 0]
original_df.boxplot(column='overall_score', by='model', ax=ax)
ax.set_title('Overall Score by Model', fontweight='bold')
ax.set_xlabel('Model')
ax.set_ylabel('Overall Score (1-5)')
plt.sca(ax)
plt.xticks(rotation=45, ha='right')

# Subscores by Model
ax = axes[0, 1]
subscore_means = original_df.groupby('model')[['factual_consistency', 'clarity', 'keypoints_coverage']].mean()
subscore_means.plot(kind='bar', ax=ax)
ax.set_title('Subscore Means by Model', fontweight='bold')
ax.set_xlabel('Model')
ax.set_ylabel('Mean Score (1-5)')
ax.legend(['Factual', 'Clarity', 'Keypoints'], loc='lower right')
plt.sca(ax)
plt.xticks(rotation=45, ha='right')

# Score distribution heatmap
ax = axes[1, 0]
score_counts = pd.crosstab(original_df['model'], original_df['overall_score'], normalize='index') * 100
sns.heatmap(score_counts, annot=True, fmt='.1f', cmap='YlOrRd', ax=ax)
ax.set_title('Score Distribution by Model (%)', fontweight='bold')
ax.set_xlabel('Overall Score')
ax.set_ylabel('Model')

# Mean scores comparison
ax = axes[1, 1]
model_means = original_df.groupby('model')['overall_score'].mean().sort_values()
model_means.plot(kind='barh', ax=ax, color='steelblue')
ax.set_title('Mean Overall Score by Model', fontweight='bold')
ax.set_xlabel('Mean Score (1-5)')
ax.set_ylabel('Model')
ax.axvline(original_df['overall_score'].mean(), color='red', linestyle='--', label=f"Overall Mean: {original_df['overall_score'].mean():.2f}")
ax.legend()

plt.tight_layout()
plt.savefig(output_dir / "model_comparison.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {output_dir}/model_comparison.png")
plt.close()

# ============================================================================
# 4. PERTURBATION ANALYSIS
# ============================================================================

print("\n" + "="*70)
print("4. PERTURBATION ANALYSIS")
print("="*70)

# Compare original vs perturbations
pert_stats = df.groupby('perturbation').agg({
    'overall_score': ['mean', 'std', 'count'],
    'factual_consistency': 'mean',
    'clarity': 'mean',
    'keypoints_coverage': 'mean'
}).round(2)

print(pert_stats)
pert_stats.to_csv(output_dir / "perturbation_comparison.csv")
print(f"   Saved: {output_dir}/perturbation_comparison.csv")

# Visualize perturbation impact
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('GPT-4o-mini Judge: Perturbation Impact Analysis', fontsize=16, fontweight='bold')

perturbations = sorted(df['perturbation'].unique())

# Overall score by perturbation
ax = axes[0, 0]
df.boxplot(column='overall_score', by='perturbation', ax=ax)
ax.set_title('Overall Score by Perturbation Type', fontweight='bold')
ax.set_xlabel('Perturbation')
ax.set_ylabel('Overall Score (1-5)')
plt.sca(ax)
plt.xticks(rotation=45, ha='right')

# Subscores by perturbation
ax = axes[0, 1]
pert_subscores = df.groupby('perturbation')[['factual_consistency', 'clarity', 'keypoints_coverage']].mean()
pert_subscores.plot(kind='bar', ax=ax)
ax.set_title('Subscore Means by Perturbation', fontweight='bold')
ax.set_xlabel('Perturbation')
ax.set_ylabel('Mean Score (1-5)')
ax.legend(['Factual', 'Clarity', 'Keypoints'], loc='lower right')
plt.sca(ax)
plt.xticks(rotation=45, ha='right')

# Perturbation impact by model
ax = axes[1, 0]
pivot_data = df.pivot_table(values='overall_score', index='model', columns='perturbation', aggfunc='mean')
sns.heatmap(pivot_data, annot=True, fmt='.2f', cmap='RdYlGn', center=3, ax=ax)
ax.set_title('Mean Overall Score: Model × Perturbation', fontweight='bold')
ax.set_xlabel('Perturbation')
ax.set_ylabel('Model')

# Perturbation delta from original
ax = axes[1, 1]
original_means = df[df['perturbation'] == 'original'].groupby('model')['overall_score'].mean()
perturbation_deltas = []
for pert in [p for p in perturbations if p != 'original']:
    pert_means = df[df['perturbation'] == pert].groupby('model')['overall_score'].mean()
    delta = (pert_means - original_means).mean()
    perturbation_deltas.append({'perturbation': pert, 'delta': delta})

delta_df = pd.DataFrame(perturbation_deltas).sort_values('delta')
delta_df.plot(x='perturbation', y='delta', kind='bar', ax=ax, legend=False, color='coral')
ax.set_title('Mean Score Change from Original', fontweight='bold')
ax.set_xlabel('Perturbation')
ax.set_ylabel('Score Delta')
ax.axhline(0, color='black', linestyle='-', linewidth=0.5)
plt.sca(ax)
plt.xticks(rotation=45, ha='right')

plt.tight_layout()
plt.savefig(output_dir / "perturbation_analysis.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {output_dir}/perturbation_analysis.png")
plt.close()

# ============================================================================
# 5. DETAILED MODEL ANALYSIS
# ============================================================================

print("\n" + "="*70)
print("5. DETAILED PER-MODEL ANALYSIS")
print("="*70)

for model in sorted(df['model'].unique()):
    model_df = df[df['model'] == model]
    
    print(f"\n   Model: {model}")
    print(f"   Evaluations: {len(model_df)}")
    print(f"   Mean Overall Score: {model_df['overall_score'].mean():.2f}")
    
    # Create detailed plot for each model
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f'GPT-4o-mini Judge: Detailed Analysis of {model}', fontsize=14, fontweight='bold')
    
    # Score distribution
    ax = axes[0, 0]
    model_df['overall_score'].value_counts().sort_index().plot(kind='bar', ax=ax, color='steelblue')
    ax.set_title('Overall Score Distribution', fontweight='bold')
    ax.set_xlabel('Score')
    ax.set_ylabel('Count')
    
    # Subscores by perturbation
    ax = axes[0, 1]
    pert_scores = model_df.groupby('perturbation')[['factual_consistency', 'clarity', 'keypoints_coverage', 'overall_score']].mean()
    pert_scores.plot(kind='bar', ax=ax)
    ax.set_title('Scores by Perturbation Type', fontweight='bold')
    ax.set_xlabel('Perturbation')
    ax.set_ylabel('Mean Score')
    ax.legend(['Factual', 'Clarity', 'Keypoints', 'Overall'])
    plt.sca(ax)
    plt.xticks(rotation=45, ha='right')
    
    # Score correlation
    ax = axes[1, 0]
    corr = model_df[['overall_score', 'factual_consistency', 'clarity', 'keypoints_coverage']].corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax, 
                xticklabels=['Overall', 'Factual', 'Clarity', 'Keypoints'],
                yticklabels=['Overall', 'Factual', 'Clarity', 'Keypoints'])
    ax.set_title('Score Correlations', fontweight='bold')
    
    # Statistics table
    ax = axes[1, 1]
    ax.axis('off')
    stats_text = f"""
    Model Statistics:
    
    Overall Score:
      Mean:   {model_df['overall_score'].mean():.2f}
      Std:    {model_df['overall_score'].std():.2f}
      Median: {model_df['overall_score'].median():.1f}
      Min:    {model_df['overall_score'].min()}
      Max:    {model_df['overall_score'].max()}
    
    Subscores (Mean):
      Factual:   {model_df['factual_consistency'].mean():.2f}
      Clarity:   {model_df['clarity'].mean():.2f}
      Keypoints: {model_df['keypoints_coverage'].mean():.2f}
    
    Perturbations:
      Total: {len(model_df)}
      Per Type: {len(model_df) // 5}
    """
    ax.text(0.1, 0.5, stats_text, fontsize=10, verticalalignment='center', fontfamily='monospace')
    
    plt.tight_layout()
    plt.savefig(output_dir / f"model_{model.replace('/', '_')}_detail.png", dpi=300, bbox_inches='tight')
    plt.close()

print(f"   Saved: {len(df['model'].unique())} detailed model plots")

# ============================================================================
# 6. HALLUCINATION AND MISSING POINTS ANALYSIS
# ============================================================================

print("\n" + "="*70)
print("6. HALLUCINATION & MISSING POINTS ANALYSIS")
print("="*70)

# Parse JSON fields
df['hallucination_count'] = df['hallucination_flags'].apply(lambda x: len(json.loads(x)) if pd.notna(x) else 0)
df['missing_points_count'] = df['missing_key_points'].apply(lambda x: len(json.loads(x)) if pd.notna(x) else 0)

hallucination_stats = df.groupby('model').agg({
    'hallucination_count': ['sum', 'mean'],
    'missing_points_count': ['sum', 'mean']
}).round(2)

print(hallucination_stats)
hallucination_stats.to_csv(output_dir / "issues_by_model.csv")
print(f"   Saved: {output_dir}/issues_by_model.csv")

# Visualize issues
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('GPT-4o-mini Judge: Issues by Model', fontsize=14, fontweight='bold')

# Hallucinations
ax = axes[0]
hall_by_model = df.groupby('model')['hallucination_count'].sum().sort_values(ascending=False)
hall_by_model.plot(kind='barh', ax=ax, color='red', alpha=0.7)
ax.set_title('Total Hallucinations Detected', fontweight='bold')
ax.set_xlabel('Count')
ax.set_ylabel('Model')

# Missing Points
ax = axes[1]
missing_by_model = df.groupby('model')['missing_points_count'].sum().sort_values(ascending=False)
missing_by_model.plot(kind='barh', ax=ax, color='orange', alpha=0.7)
ax.set_title('Total Missing Key Points', fontweight='bold')
ax.set_xlabel('Count')
ax.set_ylabel('Model')

plt.tight_layout()
plt.savefig(output_dir / "issues_analysis.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {output_dir}/issues_analysis.png")
plt.close()

# ============================================================================
# 7. SUMMARY REPORT
# ============================================================================

print("\n" + "="*70)
print("7. GENERATING SUMMARY REPORT")
print("="*70)

report = []
report.append("# GPT-4o-mini Judge - Comprehensive Analysis Report\n")
report.append(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
report.append("=" * 70 + "\n\n")

report.append("## 1. Overview\n\n")
report.append(f"- **Total Evaluations**: {len(df)}\n")
report.append(f"- **Models Evaluated**: {df['model'].nunique()} ({', '.join(sorted(df['model'].unique()))})\n")
report.append(f"- **Documents**: {df['title'].nunique()}\n")
report.append(f"- **Perturbation Types**: {df['perturbation'].nunique()} ({', '.join(sorted(df['perturbation'].unique()))})\n\n")

report.append("## 2. Overall Score Statistics\n\n")
report.append(f"- **Mean**: {df['overall_score'].mean():.2f}/5\n")
report.append(f"- **Median**: {df['overall_score'].median():.1f}/5\n")
report.append(f"- **Std Dev**: {df['overall_score'].std():.2f}\n")
report.append(f"- **Range**: {df['overall_score'].min()}-{df['overall_score'].max()}\n\n")

report.append("### Score Distribution:\n")
for score in sorted(df['overall_score'].unique()):
    count = len(df[df['overall_score'] == score])
    pct = count / len(df) * 100
    report.append(f"- **Score {score}**: {count} ({pct:.1f}%)\n")
report.append("\n")

report.append("## 3. Model Rankings (Original Summaries)\n\n")
orig_means = original_df.groupby('model')['overall_score'].mean().sort_values(ascending=False)
for rank, (model, score) in enumerate(orig_means.items(), 1):
    report.append(f"{rank}. **{model}**: {score:.2f}/5\n")
report.append("\n")

report.append("## 4. Perturbation Impact\n\n")
orig_mean = df[df['perturbation'] == 'original']['overall_score'].mean()
report.append(f"- **Original Mean**: {orig_mean:.2f}/5\n\n")
for pert in sorted(df['perturbation'].unique()):
    if pert != 'original':
        pert_mean = df[df['perturbation'] == pert]['overall_score'].mean()
        delta = pert_mean - orig_mean
        report.append(f"- **{pert}**: {pert_mean:.2f}/5 (Δ {delta:+.2f})\n")
report.append("\n")

report.append("## 5. Key Findings\n\n")

# Find best and worst models
best_model = orig_means.index[0]
worst_model = orig_means.index[-1]
report.append(f"- **Best Performing Model**: {best_model} ({orig_means[best_model]:.2f}/5)\n")
report.append(f"- **Lowest Performing Model**: {worst_model} ({orig_means[worst_model]:.2f}/5)\n")

# Most impactful perturbation
pert_deltas = []
for pert in [p for p in df['perturbation'].unique() if p != 'original']:
    delta = df[df['perturbation'] == pert]['overall_score'].mean() - orig_mean
    pert_deltas.append((pert, delta))
pert_deltas.sort(key=lambda x: abs(x[1]), reverse=True)
report.append(f"- **Most Impactful Perturbation**: {pert_deltas[0][0]} (Δ {pert_deltas[0][1]:+.2f})\n")

# Hallucinations and missing points
total_hall = df['hallucination_count'].sum()
total_missing = df['missing_points_count'].sum()
report.append(f"- **Total Hallucinations Detected**: {total_hall}\n")
report.append(f"- **Total Missing Key Points**: {total_missing}\n\n")

report.append("## 6. Files Generated\n\n")
report.append("### Data Files:\n")
report.append("- `overall_statistics.csv` - Overall score statistics\n")
report.append("- `model_comparison_original.csv` - Model comparison (original summaries)\n")
report.append("- `perturbation_comparison.csv` - Perturbation impact statistics\n")
report.append("- `issues_by_model.csv` - Hallucinations and missing points by model\n\n")

report.append("### Visualizations:\n")
report.append("- `score_distributions.png` - Score distribution histograms\n")
report.append("- `model_comparison.png` - Model comparison charts\n")
report.append("- `perturbation_analysis.png` - Perturbation impact analysis\n")
report.append("- `issues_analysis.png` - Hallucinations and missing points\n")
report.append("- `model_*_detail.png` - Detailed analysis for each model\n\n")

report_text = ''.join(report)

# Save report
with open(output_dir / "ANALYSIS_REPORT.md", 'w') as f:
    f.write(report_text)

print(f"   Saved: {output_dir}/ANALYSIS_REPORT.md")

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "="*70)
print("✅ ANALYSIS COMPLETE!")
print("="*70)
print(f"\nAll results saved to: {output_dir}/")
print("\nGenerated files:")
print("  📊 4 data CSV files")
print(f"  📈 {4 + len(df['model'].unique())} visualization PNG files")
print("  📄 1 comprehensive report (ANALYSIS_REPORT.md)")
print("\nKey Statistics:")
print(f"  Mean Overall Score: {df['overall_score'].mean():.2f}/5")
print(f"  Best Model: {orig_means.index[0]} ({orig_means.iloc[0]:.2f}/5)")
print(f"  Score Range: {df['overall_score'].min()}-{df['overall_score'].max()}")
print(f"  Total Issues Found: {total_hall} hallucinations, {total_missing} missing points")
print("\n" + "="*70)
