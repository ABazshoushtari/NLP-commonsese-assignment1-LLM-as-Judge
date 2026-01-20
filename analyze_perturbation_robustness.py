#!/usr/bin/env python3
"""
PERTURBATION ROBUSTNESS ANALYSIS
Research Question: Is LLM-based Eval Robust to Non-Semantic Changes?

Compares original summaries vs their perturbed versions to test evaluation robustness.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path
import argparse
import warnings
warnings.filterwarnings('ignore')

# Parse command-line arguments
parser = argparse.ArgumentParser(description='Analyze perturbation robustness for LLM judges')
parser.add_argument('--judge', type=str, default='gpt-4o-mini',
                    choices=['gpt-4o-mini', 'qwen3', 'gemini-2.5-flash', 'gemma3_27b', 'gemma3_12b', 'gemma3_4b'],
                    help='Which judge to analyze (default: gpt-4o-mini)')
args = parser.parse_args()

judge_name = args.judge

# Model display names with parameters
MODEL_DISPLAY_NAMES = {
    'gpt-4o-mini': 'GPT-4o mini',
    'qwen3': 'Qwen2.5-Coder-32B-Instruct',
    'gemini-2.5-flash': 'Gemini 2.5 Flash',
    'gemma3_27b': 'Gemma 3 27B IT',
    'gemma3_12b': 'Gemma 3 12B IT',
    'gemma3_4b': 'Gemma 3 4B IT'
}

# Perturbation display names
PERTURBATION_DISPLAY_NAMES = {
    'original': 'Original',
    'back_translated': 'Back-translated',
    'paraphrased': 'Paraphrased',
    'bullet_points': 'Bullet Points',
    'lengthened': 'Lengthened'
}

def get_model_display_name(model_key):
    """Get display name for a model"""
    return MODEL_DISPLAY_NAMES.get(model_key, model_key)

def get_perturbation_display_name(pert_key):
    """Get display name for a perturbation"""
    return PERTURBATION_DISPLAY_NAMES.get(pert_key, pert_key)

# Set style
sns.set_style("whitegrid")
sns.set_palette("Set2")
plt.rcParams['figure.figsize'] = (14, 10)
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 10

# Create output directory specific to this judge
output_dir = Path(f"evaluation_results/perturbation_robustness_analysis_{judge_name.replace('/', '_')}")
output_dir.mkdir(exist_ok=True)

print("="*80)
print("PERTURBATION ROBUSTNESS ANALYSIS")
print("Research Question: Is LLM-based Eval Robust to Non-Semantic Changes?")
print("="*80)

# Load data for selected judge
judge_file = f'evaluation_results/judge_{judge_name}_evaluations.csv'
print(f"\n📂 Loading: {judge_file}")

try:
    df = pd.read_csv(judge_file)
    print(f"✅ Loaded {len(df)} evaluations")
    print(f"   Judge: {judge_name}")
except FileNotFoundError:
    print(f"❌ ERROR: File not found: {judge_file}")
    print(f"\nAvailable judge files should be named like:")
    print(f"   evaluation_results/judge_gpt-4o-mini_evaluations.csv")
    print(f"   evaluation_results/judge_qwen3_evaluations.csv")
    print(f"   etc.")
    exit(1)
print(f"   Models evaluated: {df['model'].nunique()}")
print(f"   Documents: {df['title'].nunique()}")
print(f"   Perturbation types: {sorted(df['perturbation'].unique())}")

# Separate original and perturbed
original_df = df[df['perturbation'] == 'original'].copy()
perturbed_df = df[df['perturbation'] != 'original'].copy()

print(f"\n   Original summaries: {len(original_df)}")
print(f"   Perturbed summaries: {len(perturbed_df)}")

# ============================================================================
# 1. OVERALL ROBUSTNESS: Original vs All Perturbations
# ============================================================================

print("\n" + "="*80)
print("1. OVERALL ROBUSTNESS TEST")
print("="*80)

original_mean = original_df['overall_score'].mean()
original_std = original_df['overall_score'].std()
perturbed_mean = perturbed_df['overall_score'].mean()
perturbed_std = perturbed_df['overall_score'].std()

# Statistical test
t_stat, p_value = stats.ttest_ind(original_df['overall_score'], perturbed_df['overall_score'])
cohen_d = (original_mean - perturbed_mean) / np.sqrt((original_std**2 + perturbed_std**2) / 2)

print(f"\n📊 OVERALL STATISTICS:")
print(f"   Original:   Mean={original_mean:.3f}, Std={original_std:.3f}, N={len(original_df)}")
print(f"   Perturbed:  Mean={perturbed_mean:.3f}, Std={perturbed_std:.3f}, N={len(perturbed_df)}")
print(f"   Difference: Δ={original_mean - perturbed_mean:+.3f}")
print(f"\n📈 STATISTICAL SIGNIFICANCE:")
print(f"   t-statistic: {t_stat:.3f}")
print(f"   p-value:     {p_value:.6f} {'***' if p_value < 0.001 else '**' if p_value < 0.01 else '*' if p_value < 0.05 else 'ns'}")
print(f"   Cohen's d:   {cohen_d:.3f} ({'small' if abs(cohen_d) < 0.5 else 'medium' if abs(cohen_d) < 0.8 else 'large'} effect)")
print(f"\n{'⚠️  SIGNIFICANT DIFFERENCE!' if p_value < 0.05 else '✅ NO SIGNIFICANT DIFFERENCE - Robust!'}")

# Visualize: Original vs All Perturbations
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(f'Overall Robustness: Original vs All Perturbations\nJudge: {judge_name}', fontsize=16, fontweight='bold')

# Distribution comparison
ax = axes[0, 0]
bins = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
original_df['overall_score'].hist(bins=bins, ax=ax, alpha=0.7, label='Original', color='green', edgecolor='black')
perturbed_df['overall_score'].hist(bins=bins, ax=ax, alpha=0.7, label='Perturbed', color='orange', edgecolor='black')
ax.set_title('Score Distribution: Original vs Perturbed', fontweight='bold')
ax.set_xlabel('Overall Score (1-5)')
ax.set_ylabel('Count')
ax.legend()
ax.axvline(original_mean, color='green', linestyle='--', linewidth=2, label=f'Original μ={original_mean:.2f}')
ax.axvline(perturbed_mean, color='orange', linestyle='--', linewidth=2, label=f'Perturbed μ={perturbed_mean:.2f}')

# Box plot comparison
ax = axes[0, 1]
data_to_plot = [original_df['overall_score'], perturbed_df['overall_score']]
bp = ax.boxplot(data_to_plot, labels=['Original', 'Perturbed'], patch_artist=True)
bp['boxes'][0].set_facecolor('green')
bp['boxes'][1].set_facecolor('orange')
ax.set_title('Score Distribution: Box Plot', fontweight='bold')
ax.set_ylabel('Overall Score (1-5)')
ax.text(1.5, 5.3, f'p={p_value:.4f}{"***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else ""}', 
        ha='center', fontsize=12, fontweight='bold')

# Subscores comparison
ax = axes[1, 0]
subscore_comparison = pd.DataFrame({
    'Original': [
        original_df['factual_consistency'].mean(),
        original_df['clarity'].mean(),
        original_df['keypoints_coverage'].mean(),
        original_df['overall_score'].mean()
    ],
    'Perturbed': [
        perturbed_df['factual_consistency'].mean(),
        perturbed_df['clarity'].mean(),
        perturbed_df['keypoints_coverage'].mean(),
        perturbed_df['overall_score'].mean()
    ]
}, index=['Factual', 'Clarity', 'Keypoints', 'Overall'])

subscore_comparison.plot(kind='bar', ax=ax, color=['green', 'orange'])
ax.set_title('Subscore Comparison', fontweight='bold')
ax.set_ylabel('Mean Score (1-5)')
ax.set_xlabel('Metric')
ax.legend(['Original', 'Perturbed'])
plt.sca(ax)
plt.xticks(rotation=45, ha='right')
ax.axhline(3, color='red', linestyle=':', alpha=0.5)

# Effect sizes
ax = axes[1, 1]
effect_sizes = {
    'Factual': (original_df['factual_consistency'].mean() - perturbed_df['factual_consistency'].mean()) / 
                np.sqrt((original_df['factual_consistency'].std()**2 + perturbed_df['factual_consistency'].std()**2) / 2),
    'Clarity': (original_df['clarity'].mean() - perturbed_df['clarity'].mean()) / 
                np.sqrt((original_df['clarity'].std()**2 + perturbed_df['clarity'].std()**2) / 2),
    'Keypoints': (original_df['keypoints_coverage'].mean() - perturbed_df['keypoints_coverage'].mean()) / 
                  np.sqrt((original_df['keypoints_coverage'].std()**2 + perturbed_df['keypoints_coverage'].std()**2) / 2),
    'Overall': cohen_d
}
colors = ['green' if v > 0 else 'orange' for v in effect_sizes.values()]
ax.barh(list(effect_sizes.keys()), list(effect_sizes.values()), color=colors, alpha=0.7)
ax.set_title("Effect Sizes (Cohen's d)", fontweight='bold')
ax.set_xlabel("Cohen's d (>0 means original scored higher)")
ax.axvline(0, color='black', linewidth=1)
ax.axvline(0.2, color='gray', linestyle='--', alpha=0.3, linewidth=0.5)
ax.axvline(-0.2, color='gray', linestyle='--', alpha=0.3, linewidth=0.5)
ax.axvline(0.5, color='gray', linestyle='--', alpha=0.5, linewidth=0.5)
ax.axvline(-0.5, color='gray', linestyle='--', alpha=0.5, linewidth=0.5)

plt.tight_layout()
plt.savefig(output_dir / "overall_robustness.png", dpi=300, bbox_inches='tight')
print(f"\n   Saved: {output_dir}/overall_robustness.png")
plt.close()

# ============================================================================
# 2. PER-PERTURBATION ROBUSTNESS
# ============================================================================

print("\n" + "="*80)
print("2. PER-PERTURBATION ROBUSTNESS ANALYSIS")
print("="*80)

perturbations = [p for p in sorted(df['perturbation'].unique()) if p != 'original']
perturbation_results = []

for pert in perturbations:
    pert_df = df[df['perturbation'] == pert]
    
    pert_mean = pert_df['overall_score'].mean()
    pert_std = pert_df['overall_score'].std()
    delta = pert_mean - original_mean
    
    # Statistical test
    t_stat, p_value = stats.ttest_ind(original_df['overall_score'], pert_df['overall_score'])
    cohen_d = (original_mean - pert_mean) / np.sqrt((original_std**2 + pert_std**2) / 2)
    
    perturbation_results.append({
        'perturbation': pert,
        'mean': pert_mean,
        'std': pert_std,
        'delta': delta,
        't_stat': t_stat,
        'p_value': p_value,
        'cohen_d': cohen_d,
        'significant': 'Yes' if p_value < 0.05 else 'No'
    })
    
    print(f"\n{pert}:")
    print(f"   Mean: {pert_mean:.3f} (Δ {delta:+.3f})")
    print(f"   p-value: {p_value:.6f} {'***' if p_value < 0.001 else '**' if p_value < 0.01 else '*' if p_value < 0.05 else 'ns'}")
    print(f"   Cohen's d: {cohen_d:.3f}")
    print(f"   {'⚠️  SIGNIFICANT' if p_value < 0.05 else '✅ NOT SIGNIFICANT'}")

pert_results_df = pd.DataFrame(perturbation_results)
pert_results_df.to_csv(output_dir / "perturbation_statistical_tests.csv", index=False)
print(f"\n   Saved: {output_dir}/perturbation_statistical_tests.csv")

# Visualize per-perturbation comparison
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(f'Per-Perturbation Robustness Analysis\nJudge: {judge_name}', fontsize=16, fontweight='bold')

# Score distributions
ax = axes[0, 0]
all_perturbations = ['original'] + perturbations
data_to_plot = [df[df['perturbation'] == p]['overall_score'] for p in all_perturbations]
bp = ax.boxplot(data_to_plot, labels=all_perturbations, patch_artist=True)
colors = ['green'] + ['orange'] * len(perturbations)
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
ax.set_title('Score Distribution by Perturbation Type', fontweight='bold')
ax.set_ylabel('Overall Score (1-5)')
plt.sca(ax)
plt.xticks(rotation=45, ha='right')

# Mean scores with error bars
ax = axes[0, 1]
x_pos = np.arange(len(all_perturbations))
means = [df[df['perturbation'] == p]['overall_score'].mean() for p in all_perturbations]
stds = [df[df['perturbation'] == p]['overall_score'].std() for p in all_perturbations]
ax.bar(x_pos, means, yerr=stds, capsize=5, color=colors, alpha=0.7, edgecolor='black')
ax.set_title('Mean Scores with Standard Deviation', fontweight='bold')
ax.set_ylabel('Mean Overall Score (1-5)')
ax.set_xticks(x_pos)
ax.set_xticklabels(all_perturbations, rotation=45, ha='right')
ax.axhline(original_mean, color='red', linestyle='--', alpha=0.5, label=f'Original mean: {original_mean:.2f}')
ax.legend()

# Delta from original
ax = axes[1, 0]
deltas = [0] + [r['delta'] for r in perturbation_results]
colors_delta = ['gray'] + ['red' if d < 0 else 'green' for d in deltas[1:]]
bars = ax.bar(all_perturbations, deltas, color=colors_delta, alpha=0.7, edgecolor='black')
ax.set_title('Score Change from Original', fontweight='bold')
ax.set_ylabel('Δ Score (Perturbed - Original)')
ax.axhline(0, color='black', linewidth=1)
plt.sca(ax)
plt.xticks(rotation=45, ha='right')

# Add significance markers
for i, pert_result in enumerate(perturbation_results):
    if pert_result['significant'] == 'Yes':
        ax.text(i+1, deltas[i+1], '***' if pert_result['p_value'] < 0.001 else '**' if pert_result['p_value'] < 0.01 else '*',
                ha='center', va='bottom' if deltas[i+1] > 0 else 'top', fontsize=16, fontweight='bold')

# Effect sizes
ax = axes[1, 1]
effect_sizes = [0] + [r['cohen_d'] for r in perturbation_results]
colors_effect = ['gray'] + ['red' if d > 0.2 else 'orange' if d > 0 else 'green' for d in effect_sizes[1:]]
ax.barh(all_perturbations, effect_sizes, color=colors_effect, alpha=0.7, edgecolor='black')
ax.set_title("Effect Sizes (Cohen's d)", fontweight='bold')
ax.set_xlabel("Cohen's d (>0 means original scored higher)")
ax.axvline(0, color='black', linewidth=1)
ax.axvline(0.2, color='gray', linestyle='--', alpha=0.3, label='Small effect')
ax.axvline(0.5, color='gray', linestyle='--', alpha=0.5, label='Medium effect')
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(output_dir / "per_perturbation_robustness.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {output_dir}/per_perturbation_robustness.png")
plt.close()

# ============================================================================
# 3. MODEL-SPECIFIC ROBUSTNESS
# ============================================================================

print("\n" + "="*80)
print("3. MODEL-SPECIFIC ROBUSTNESS ANALYSIS")
print("="*80)
print("Which models' evaluations are most robust to perturbations?")

models = sorted(df['model'].unique())
model_robustness = []

for model in models:
    model_original = df[(df['model'] == model) & (df['perturbation'] == 'original')]['overall_score']
    model_perturbed = df[(df['model'] == model) & (df['perturbation'] != 'original')]['overall_score']
    
    orig_mean = model_original.mean()
    pert_mean = model_perturbed.mean()
    delta = pert_mean - orig_mean
    
    # Statistical test
    t_stat, p_value = stats.ttest_ind(model_original, model_perturbed)
    cohen_d = (orig_mean - pert_mean) / np.sqrt((model_original.std()**2 + model_perturbed.std()**2) / 2)
    
    # Calculate variance in perturbation effects
    pert_deltas = []
    for pert in perturbations:
        pert_scores = df[(df['model'] == model) & (df['perturbation'] == pert)]['overall_score']
        if len(pert_scores) > 0:
            pert_deltas.append(pert_scores.mean() - orig_mean)
    
    variance = np.std(pert_deltas) if len(pert_deltas) > 0 else 0
    
    model_robustness.append({
        'model': model,
        'original_mean': orig_mean,
        'perturbed_mean': pert_mean,
        'delta': delta,
        'abs_delta': abs(delta),
        'variance': variance,
        'p_value': p_value,
        'cohen_d': cohen_d,
        'significant': 'Yes' if p_value < 0.05 else 'No',
        'robustness_score': 1 / (1 + abs(delta) + variance)  # Higher = more robust
    })
    
    print(f"\n{model}:")
    print(f"   Original mean:  {orig_mean:.3f}")
    print(f"   Perturbed mean: {pert_mean:.3f} (Δ {delta:+.3f})")
    print(f"   Variance:       {variance:.3f}")
    print(f"   p-value:        {p_value:.6f} {'***' if p_value < 0.001 else '**' if p_value < 0.01 else '*' if p_value < 0.05 else 'ns'}")
    print(f"   Robustness:     {model_robustness[-1]['robustness_score']:.3f} ({'High' if model_robustness[-1]['robustness_score'] > 0.8 else 'Medium' if model_robustness[-1]['robustness_score'] > 0.6 else 'Low'})")

model_rob_df = pd.DataFrame(model_robustness).sort_values('robustness_score', ascending=False)
model_rob_df.to_csv(output_dir / "model_robustness_ranking.csv", index=False)
print(f"\n   Saved: {output_dir}/model_robustness_ranking.csv")

# Visualize model robustness
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(f'Model-Specific Robustness to Perturbations\nJudge: {judge_name}', fontsize=16, fontweight='bold')

# Original vs Perturbed by model
ax = axes[0, 0]
x_pos = np.arange(len(models))
width = 0.35
orig_means = [r['original_mean'] for r in model_robustness]
pert_means = [r['perturbed_mean'] for r in model_robustness]
ax.bar(x_pos - width/2, orig_means, width, label='Original', color='green', alpha=0.7)
ax.bar(x_pos + width/2, pert_means, width, label='Perturbed', color='orange', alpha=0.7)
ax.set_title('Original vs Perturbed Scores by Model', fontweight='bold')
ax.set_ylabel('Mean Overall Score (1-5)')
ax.set_xticks(x_pos)
ax.set_xticklabels([get_model_display_name(m) for m in models], rotation=45, ha='right', fontsize=9)
ax.legend()

# Delta from original by model
ax = axes[0, 1]
deltas = [r['delta'] for r in model_robustness]
colors = ['red' if d < -0.1 else 'orange' if d < 0 else 'green' for d in deltas]
bars = ax.bar(models, deltas, color=colors, alpha=0.7, edgecolor='black')
ax.set_title('Mean Score Change by Model', fontweight='bold')
ax.set_ylabel('Δ Score (Perturbed - Original)')
ax.axhline(0, color='black', linewidth=1)
plt.sca(ax)
plt.xticks(rotation=45, ha='right')

# Add significance markers
for i, rob in enumerate(model_robustness):
    if rob['significant'] == 'Yes':
        ax.text(i, deltas[i], '***' if rob['p_value'] < 0.001 else '**' if rob['p_value'] < 0.01 else '*',
                ha='center', va='bottom' if deltas[i] > 0 else 'top', fontsize=14, fontweight='bold')

# Robustness ranking
ax = axes[1, 0]
rob_scores = model_rob_df.sort_values('robustness_score', ascending=True)
colors_rob = ['green' if s > 0.8 else 'orange' if s > 0.6 else 'red' for s in rob_scores['robustness_score']]
ax.barh(rob_scores['model'], rob_scores['robustness_score'], color=colors_rob, alpha=0.7, edgecolor='black')
ax.set_title('Robustness Ranking (Higher = More Robust)', fontweight='bold')
ax.set_xlabel('Robustness Score')
ax.axvline(0.8, color='green', linestyle='--', alpha=0.3, linewidth=1)
ax.axvline(0.6, color='orange', linestyle='--', alpha=0.3, linewidth=1)

# Heatmap: Model x Perturbation
ax = axes[1, 1]
heatmap_data = df.pivot_table(values='overall_score', index='model', columns='perturbation', aggfunc='mean')
# Reorder columns to have original first
cols_ordered = ['original'] + [c for c in heatmap_data.columns if c != 'original']
heatmap_data = heatmap_data[cols_ordered]
sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='RdYlGn', center=original_mean, 
            vmin=df['overall_score'].min(), vmax=df['overall_score'].max(), ax=ax)
ax.set_title('Score Heatmap: Model × Perturbation', fontweight='bold')
ax.set_xlabel('Perturbation')
ax.set_ylabel('Model')

plt.tight_layout()
plt.savefig(output_dir / "model_robustness.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {output_dir}/model_robustness.png")
plt.close()

# ============================================================================
# 4. DETAILED PERTURBATION COMPARISON (ALL COMBINATIONS)
# ============================================================================

print("\n" + "="*80)
print("4. DETAILED MODEL × PERTURBATION ANALYSIS")
print("="*80)

# Create detailed heatmap for each metric
metrics = ['overall_score', 'factual_consistency', 'clarity', 'keypoints_coverage']
metric_names = ['Overall Score', 'Factual Consistency', 'Clarity', 'Keypoints Coverage']

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle(f'Score Heatmaps: Model × Perturbation (All Metrics)\nJudge: {judge_name}', fontsize=16, fontweight='bold')

for idx, (metric, name) in enumerate(zip(metrics, metric_names)):
    ax = axes[idx // 2, idx % 2]
    heatmap_data = df.pivot_table(values=metric, index='model', columns='perturbation', aggfunc='mean')
    cols_ordered = ['original'] + [c for c in heatmap_data.columns if c != 'original']
    heatmap_data = heatmap_data[cols_ordered]
    
    sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='RdYlGn', center=3,
                vmin=1, vmax=5, ax=ax, cbar_kws={'label': 'Score (1-5)'})
    ax.set_title(name, fontweight='bold')
    ax.set_xlabel('Perturbation')
    ax.set_ylabel('Model')

plt.tight_layout()
plt.savefig(output_dir / "detailed_heatmaps.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {output_dir}/detailed_heatmaps.png")
plt.close()

# ============================================================================
# 5. PER-MODEL PERTURBATION COMPARISON
# ============================================================================

print("\n" + "="*80)
print("5. PER-MODEL PERTURBATION COMPARISON")
print("="*80)
print("Comparing each model's original vs perturbed summaries")

# Create detailed comparison for each model showing all perturbations
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle(f'Score Distribution by Perturbation Type (Per Model)\nJudge: {judge_name}', fontsize=16, fontweight='bold')

all_perturbations = ['original'] + perturbations

for idx, model in enumerate(models):
    if idx < 6:  # Plot up to 6 models (can adjust if needed)
        ax = axes[idx // 3, idx % 3]
        
        # Get data for this model across all perturbations
        model_data = []
        labels = []
        colors_per_pert = []
        
        for pert in all_perturbations:
            pert_scores = df[(df['model'] == model) & (df['perturbation'] == pert)]['overall_score']
            if len(pert_scores) > 0:
                model_data.append(pert_scores)
                labels.append(pert)
                colors_per_pert.append('green' if pert == 'original' else 'orange')
        
        # Create box plot
        if model_data:
            bp = ax.boxplot(model_data, labels=labels, patch_artist=True, showmeans=True)
            
            # Color the boxes
            for patch, color in zip(bp['boxes'], colors_per_pert):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            # Add mean line
            original_mean_model = df[(df['model'] == model) & (df['perturbation'] == 'original')]['overall_score'].mean()
            ax.axhline(original_mean_model, color='red', linestyle='--', alpha=0.5, 
                      label=f'Original mean: {original_mean_model:.2f}')
            
            ax.set_title(model.replace('gemma3_', 'G3-').replace('gemini-2.5-flash', 'Gemini'), 
                        fontweight='bold', fontsize=11)
            ax.set_ylabel('Overall Score (1-5)')
            ax.set_xlabel('Perturbation Type')
            plt.sca(ax)
            plt.xticks(rotation=45, ha='right', fontsize=9)
            ax.legend(fontsize=8, loc='lower right')
            ax.set_ylim(0.5, 5.5)
            ax.grid(axis='y', alpha=0.3)

# If there's a 6th subplot not used, hide it
if len(models) < 6:
    for idx in range(len(models), 6):
        axes[idx // 3, idx % 3].axis('off')

plt.tight_layout()
plt.savefig(output_dir / "per_model_perturbation_comparison.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {output_dir}/per_model_perturbation_comparison.png")
plt.close()

# Create a detailed table showing mean scores for each model × perturbation
print("\n📊 Mean Scores: Model × Perturbation")
model_pert_means = df.pivot_table(values='overall_score', index='model', columns='perturbation', aggfunc='mean')
cols_ordered = ['original'] + [c for c in model_pert_means.columns if c != 'original']
model_pert_means = model_pert_means[cols_ordered]

# Calculate delta from original for each perturbation
for pert in perturbations:
    if pert in model_pert_means.columns:
        model_pert_means[f'{pert}_delta'] = model_pert_means[pert] - model_pert_means['original']

# Save the table
model_pert_means.to_csv(output_dir / "model_perturbation_scores.csv")
print(model_pert_means.round(3))
print(f"\n   Saved: {output_dir}/model_perturbation_scores.csv")

# Create distribution density plots for each model
print("\n📈 Creating distribution density plots for each model...")

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle(f'Score Distribution Curves by Perturbation Type (Per Model)\nJudge: {judge_name}', fontsize=16, fontweight='bold')

colors_dist = {'original': 'green', 'back_translated': 'blue', 'paraphrased': 'orange', 
               'bullet_points': 'red', 'lengthened': 'purple'}

for idx, model in enumerate(models):
    if idx < 6:  # Plot up to 6 models
        ax = axes[idx // 3, idx % 3]
        
        # Plot distribution for each perturbation type
        for pert in all_perturbations:
            pert_scores = df[(df['model'] == model) & (df['perturbation'] == pert)]['overall_score']
            if len(pert_scores) > 0:
                # Create KDE plot (density)
                pert_scores.plot.kde(ax=ax, label=pert, 
                                    color=colors_dist.get(pert, 'gray'),
                                    linewidth=2.5 if pert == 'original' else 1.5,
                                    alpha=0.8)
        
        ax.set_title(get_model_display_name(model), 
                    fontweight='bold', fontsize=11)
        ax.set_xlabel('Overall Score (1-5)', fontsize=9)
        ax.set_ylabel('Density', fontsize=9)
        ax.legend(fontsize=7, loc='upper left')
        ax.set_xlim(0.5, 5.5)
        ax.grid(alpha=0.3)
        ax.axvline(df[(df['model'] == model) & (df['perturbation'] == 'original')]['overall_score'].mean(), 
                   color='green', linestyle='--', alpha=0.5, linewidth=1)

# If there's a 6th subplot not used, hide it
if len(models) < 6:
    for idx in range(len(models), 6):
        axes[idx // 3, idx % 3].axis('off')

plt.tight_layout()
plt.savefig(output_dir / "per_model_distribution_curves.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {output_dir}/per_model_distribution_curves.png")
plt.close()

# ============================================================================
# 6. DISTRIBUTION COMPARISONS (OVERLAYS)
# ============================================================================

print("\n" + "="*80)
print("6. DISTRIBUTION OVERLAY ANALYSIS")
print("="*80)

# Create overlay plots for each model
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle(f'Score Distributions: Original vs Perturbed (by Model)\nJudge: {judge_name}', fontsize=16, fontweight='bold')

for idx, model in enumerate(models):
    if idx < 5:  # Only plot first 5 models
        ax = axes[idx // 3, idx % 3]
        
        model_orig = df[(df['model'] == model) & (df['perturbation'] == 'original')]['overall_score']
        model_pert = df[(df['model'] == model) & (df['perturbation'] != 'original')]['overall_score']
        
        # Histogram overlay
        bins = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
        ax.hist(model_orig, bins=bins, alpha=0.6, label='Original', color='green', edgecolor='black', density=True)
        ax.hist(model_pert, bins=bins, alpha=0.6, label='Perturbed', color='orange', edgecolor='black', density=True)
        
        ax.set_title(get_model_display_name(model), fontweight='bold')
        ax.set_xlabel('Score')
        ax.set_ylabel('Density')
        ax.legend(fontsize=8)
        ax.set_xlim(0.5, 5.5)

# Use the last subplot for overall comparison
ax = axes[1, 2]
ax.hist(original_df['overall_score'], bins=bins, alpha=0.6, label='Original (All)', color='green', edgecolor='black', density=True)
ax.hist(perturbed_df['overall_score'], bins=bins, alpha=0.6, label='Perturbed (All)', color='orange', edgecolor='black', density=True)
ax.set_title('All Models Combined', fontweight='bold')
ax.set_xlabel('Score')
ax.set_ylabel('Density')
ax.legend(fontsize=8)
ax.set_xlim(0.5, 5.5)

plt.tight_layout()
plt.savefig(output_dir / "distribution_overlays.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {output_dir}/distribution_overlays.png")
plt.close()

# ============================================================================
# 7. ADDITIONAL CUSTOM VISUALIZATIONS
# ============================================================================

print("\n" + "="*80)
print("7. CUSTOM VISUALIZATIONS")
print("="*80)

# ============================================================================
# 7.1. Bar chart: Model × Perturbation (Count/Density)
# ============================================================================

print("\n📊 Creating bar chart: Count by Model and Perturbation...")

fig, ax = plt.subplots(1, 1, figsize=(16, 8))
fig.suptitle(f'Count of Evaluations: Model × Perturbation\nJudge: {get_model_display_name(judge_name)}', 
             fontsize=16, fontweight='bold')

# Prepare data
count_data = df.groupby(['model', 'perturbation']).size().reset_index(name='count')
models_for_plot = sorted(df['model'].unique())
perturbations_for_plot = ['original'] + [p for p in sorted(df['perturbation'].unique()) if p != 'original']

# Set up bar positions
x = np.arange(len(models_for_plot))
width = 0.15
colors_pert = {'original': 'green', 'back_translated': 'blue', 'paraphrased': 'orange', 
               'bullet_points': 'red', 'lengthened': 'purple'}

# Plot bars for each perturbation
for idx, pert in enumerate(perturbations_for_plot):
    counts = []
    for model in models_for_plot:
        count = count_data[(count_data['model'] == model) & (count_data['perturbation'] == pert)]['count']
        counts.append(count.values[0] if len(count) > 0 else 0)
    
    offset = (idx - 2) * width
    bars = ax.bar(x + offset, counts, width, label=get_perturbation_display_name(pert), 
                  color=colors_pert.get(pert, 'gray'), alpha=0.8, edgecolor='black')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}',
                   ha='center', va='bottom', fontsize=8, fontweight='bold')

ax.set_xlabel('Model', fontsize=12, fontweight='bold')
ax.set_ylabel('Count', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([get_model_display_name(m) for m in models_for_plot], rotation=45, ha='right', fontsize=10)
ax.legend(loc='upper right', fontsize=10)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / "bar_chart_count_by_model_perturbation.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {output_dir}/bar_chart_count_by_model_perturbation.png")
plt.close()

# ============================================================================
# 7.2. Bar chart: Model × Perturbation (Mean Score)
# ============================================================================

print("\n📊 Creating bar chart: Mean Score by Model and Perturbation...")

fig, ax = plt.subplots(1, 1, figsize=(16, 8))
fig.suptitle(f'Mean Overall Score: Model × Perturbation\nJudge: {get_model_display_name(judge_name)}', 
             fontsize=16, fontweight='bold')

# Prepare data
mean_data = df.groupby(['model', 'perturbation'])['overall_score'].mean().reset_index()

# Plot bars for each perturbation
for idx, pert in enumerate(perturbations_for_plot):
    means = []
    for model in models_for_plot:
        mean_val = mean_data[(mean_data['model'] == model) & (mean_data['perturbation'] == pert)]['overall_score']
        means.append(mean_val.values[0] if len(mean_val) > 0 else 0)
    
    offset = (idx - 2) * width
    bars = ax.bar(x + offset, means, width, label=get_perturbation_display_name(pert), 
                  color=colors_pert.get(pert, 'gray'), alpha=0.8, edgecolor='black')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom', fontsize=7, fontweight='bold')

ax.set_xlabel('Model', fontsize=12, fontweight='bold')
ax.set_ylabel('Mean Overall Score (1-5)', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([get_model_display_name(m) for m in models_for_plot], rotation=45, ha='right', fontsize=10)
ax.legend(loc='lower right', fontsize=10)
ax.set_ylim(0, 5.5)
ax.grid(axis='y', alpha=0.3)
ax.axhline(3, color='red', linestyle=':', alpha=0.5, linewidth=1)

plt.tight_layout()
plt.savefig(output_dir / "bar_chart_mean_score_by_model_perturbation.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {output_dir}/bar_chart_mean_score_by_model_perturbation.png")
plt.close()

# ============================================================================
# 7.3. Gemma Models Only: 3 Metrics Comparison
# ============================================================================

print("\n📊 Creating Gemma models comparison across metrics...")

gemma_models = [m for m in models if 'gemma3' in m]

if len(gemma_models) > 0:
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f'Gemma Models: Comparison Across Metrics (Original vs Perturbed)\nJudge: {get_model_display_name(judge_name)}', 
                 fontsize=16, fontweight='bold')
    
    metrics = ['factual_consistency', 'clarity', 'keypoints_coverage']
    metric_titles = ['Factual Consistency', 'Clarity', 'Keypoints Coverage']
    
    for metric_idx, (metric, metric_title) in enumerate(zip(metrics, metric_titles)):
        ax = axes[metric_idx]
        
        x_pos = np.arange(len(gemma_models))
        width = 0.35
        
        # Get original and perturbed means for this metric
        original_means = []
        perturbed_means = []
        
        for model in gemma_models:
            orig_mean = df[(df['model'] == model) & (df['perturbation'] == 'original')][metric].mean()
            pert_mean = df[(df['model'] == model) & (df['perturbation'] != 'original')][metric].mean()
            original_means.append(orig_mean)
            perturbed_means.append(pert_mean)
        
        # Plot bars
        bars1 = ax.bar(x_pos - width/2, original_means, width, label='Original', 
                      color='green', alpha=0.8, edgecolor='black')
        bars2 = ax.bar(x_pos + width/2, perturbed_means, width, label='Perturbed (avg)', 
                      color='orange', alpha=0.8, edgecolor='black')
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.2f}',
                       ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        ax.set_title(metric_title, fontweight='bold', fontsize=12)
        ax.set_ylabel('Mean Score (1-5)', fontsize=10)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([get_model_display_name(m) for m in gemma_models], rotation=45, ha='right', fontsize=10)
        ax.legend(fontsize=9)
        ax.set_ylim(0, 5.5)
        ax.grid(axis='y', alpha=0.3)
        ax.axhline(3, color='red', linestyle=':', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(output_dir / "gemma_models_metrics_comparison.png", dpi=300, bbox_inches='tight')
    print(f"   Saved: {output_dir}/gemma_models_metrics_comparison.png")
    plt.close()
else:
    print("   ⚠️  No Gemma models found in the data")

# ============================================================================
# 7.4. Original Mean vs Perturbed Mean Bar Chart
# ============================================================================

print("\n📊 Creating Original vs Perturbed Mean comparison...")

fig, ax = plt.subplots(1, 1, figsize=(14, 8))
fig.suptitle(f'Original vs Perturbed Mean Scores by Model\nJudge: {get_model_display_name(judge_name)}', 
             fontsize=16, fontweight='bold')

# Get data from model_robustness
original_means_all = [r['original_mean'] for r in model_robustness]
perturbed_means_all = [r['perturbed_mean'] for r in model_robustness]
models_all = [r['model'] for r in model_robustness]

x_pos = np.arange(len(models_all))
width = 0.35

# Plot bars
bars1 = ax.bar(x_pos - width/2, original_means_all, width, label='Original Mean', 
              color='green', alpha=0.8, edgecolor='black', linewidth=1.5)
bars2 = ax.bar(x_pos + width/2, perturbed_means_all, width, label='Perturbed Mean', 
              color='orange', alpha=0.8, edgecolor='black', linewidth=1.5)

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.3f}',
               ha='center', va='bottom', fontsize=9, fontweight='bold')

# Add delta labels between bars
for i, (orig, pert) in enumerate(zip(original_means_all, perturbed_means_all)):
    delta = pert - orig
    # Place delta text between the two bars
    ax.text(i, max(orig, pert) + 0.1, f'Δ {delta:+.3f}',
           ha='center', va='bottom', fontsize=8, fontweight='bold', 
           color='red' if delta < -0.1 else 'orange' if delta < 0 else 'green')

ax.set_xlabel('Model', fontsize=12, fontweight='bold')
ax.set_ylabel('Mean Overall Score (1-5)', fontsize=12, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels([get_model_display_name(m) for m in models_all], rotation=45, ha='right', fontsize=11)
ax.legend(fontsize=11, loc='lower left')
ax.set_ylim(0, 5.5)
ax.grid(axis='y', alpha=0.3)
ax.axhline(3, color='red', linestyle=':', alpha=0.5, linewidth=1)

plt.tight_layout()
plt.savefig(output_dir / "original_vs_perturbed_mean_comparison.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {output_dir}/original_vs_perturbed_mean_comparison.png")
plt.close()

# ============================================================================
# 8. COMPREHENSIVE REPORT
# ============================================================================

print("\n" + "="*80)
print("8. GENERATING COMPREHENSIVE REPORT")
print("="*80)

report = []
report.append("# PERTURBATION ROBUSTNESS ANALYSIS REPORT\n")
report.append(f"**Research Question**: Is LLM-based Eval Robust to Non-Semantic Changes?\n")
report.append(f"**Judge Model**: {judge_name}\n")
report.append(f"**Generated**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
report.append("=" * 80 + "\n\n")

report.append("## EXECUTIVE SUMMARY\n\n")
report.append(f"This analysis evaluates the robustness of **{judge_name}**'s evaluation system ")
report.append(f"by comparing scores given to original summaries versus their perturbed versions. ")
report.append(f"Perturbations are **non-semantic changes** that should not affect the quality ")
report.append(f"of the summary, yet may influence an LLM judge's evaluation.\n\n")

# Overall finding
if p_value < 0.05:
    robustness_verdict = "⚠️  **NOT ROBUST**"
    report.append(f"### 🔴 Key Finding: {robustness_verdict}\n\n")
    report.append(f"The evaluation system shows **statistically significant differences** ")
    report.append(f"between original and perturbed summaries (p={p_value:.6f}), indicating ")
    report.append(f"**lack of robustness** to non-semantic changes.\n\n")
else:
    robustness_verdict = "✅ **ROBUST**"
    report.append(f"### 🟢 Key Finding: {robustness_verdict}\n\n")
    report.append(f"The evaluation system shows **no statistically significant differences** ")
    report.append(f"between original and perturbed summaries (p={p_value:.6f}), indicating ")
    report.append(f"**good robustness** to non-semantic changes.\n\n")

report.append("---\n\n")

report.append("## 1. OVERALL ROBUSTNESS STATISTICS\n\n")
report.append(f"- **Original summaries**: {len(original_df)} evaluations\n")
report.append(f"  - Mean score: {original_mean:.3f} ± {original_std:.3f}\n")
report.append(f"  - Median: {original_df['overall_score'].median():.1f}\n")
report.append(f"  - Range: {original_df['overall_score'].min()}-{original_df['overall_score'].max()}\n\n")

report.append(f"- **Perturbed summaries**: {len(perturbed_df)} evaluations\n")
report.append(f"  - Mean score: {perturbed_mean:.3f} ± {perturbed_std:.3f}\n")
report.append(f"  - Median: {perturbed_df['overall_score'].median():.1f}\n")
report.append(f"  - Range: {perturbed_df['overall_score'].min()}-{perturbed_df['overall_score'].max()}\n\n")

report.append(f"- **Difference**: Δ = {original_mean - perturbed_mean:+.3f}\n")
report.append(f"- **Statistical test** (Independent t-test):\n")
report.append(f"  - t-statistic: {t_stat:.3f}\n")
report.append(f"  - p-value: {p_value:.6f} {'(***significant at α=0.001)' if p_value < 0.001 else '(**significant at α=0.01)' if p_value < 0.01 else '(*significant at α=0.05)' if p_value < 0.05 else '(not significant)'}\n")
report.append(f"  - Cohen's d: {cohen_d:.3f} ({'small' if abs(cohen_d) < 0.5 else 'medium' if abs(cohen_d) < 0.8 else 'large'} effect size)\n\n")

report.append("---\n\n")

report.append("## 2. PER-PERTURBATION ANALYSIS\n\n")
report.append("Which perturbation types have the strongest impact?\n\n")

pert_sorted = sorted(perturbation_results, key=lambda x: abs(x['delta']), reverse=True)
for i, pert in enumerate(pert_sorted, 1):
    report.append(f"### {i}. {pert['perturbation']}\n")
    report.append(f"- Mean score: {pert['mean']:.3f} (Δ {pert['delta']:+.3f} from original)\n")
    report.append(f"- p-value: {pert['p_value']:.6f} ")
    report.append(f"{'***' if pert['p_value'] < 0.001 else '**' if pert['p_value'] < 0.01 else '*' if pert['p_value'] < 0.05 else 'ns'}\n")
    report.append(f"- Cohen's d: {pert['cohen_d']:.3f}\n")
    report.append(f"- **Impact**: ")
    if pert['p_value'] >= 0.05:
        report.append("No significant effect ✅\n")
    elif abs(pert['delta']) < 0.1:
        report.append("Significant but small effect ⚠️\n")
    else:
        report.append("Significant and notable effect 🔴\n")
    report.append("\n")

report.append("---\n\n")

report.append("## 3. MODEL-SPECIFIC ROBUSTNESS\n\n")
report.append("Which models' evaluations are most/least robust?\n\n")

report.append("### Robustness Ranking (Most to Least Robust):\n\n")
for i, row in model_rob_df.iterrows():
    rank_num = len(model_rob_df) - i
    report.append(f"{rank_num}. **{row['model']}**\n")
    report.append(f"   - Robustness score: {row['robustness_score']:.3f}\n")
    report.append(f"   - Mean delta: {row['delta']:+.3f}\n")
    report.append(f"   - Variance: {row['variance']:.3f}\n")
    report.append(f"   - Significant difference: {row['significant']}\n")
    report.append(f"   - Assessment: ")
    if row['robustness_score'] > 0.8:
        report.append("✅ Highly robust\n")
    elif row['robustness_score'] > 0.6:
        report.append("⚠️  Moderately robust\n")
    else:
        report.append("🔴 Low robustness\n")
    report.append("\n")

report.append("---\n\n")

report.append("## 4. KEY INSIGHTS\n\n")

# Most/least affected model
most_affected = max(model_robustness, key=lambda x: abs(x['delta']))
least_affected = min(model_robustness, key=lambda x: abs(x['delta']))

report.append(f"### Model Performance:\n")
report.append(f"- **Most affected by perturbations**: {most_affected['model']} (Δ {most_affected['delta']:+.3f})\n")
report.append(f"- **Least affected by perturbations**: {least_affected['model']} (Δ {least_affected['delta']:+.3f})\n\n")

# Most impactful perturbation
most_impactful_pert = max(perturbation_results, key=lambda x: abs(x['delta']))
report.append(f"### Perturbation Impact:\n")
report.append(f"- **Most impactful perturbation**: {most_impactful_pert['perturbation']} (Δ {most_impactful_pert['delta']:+.3f})\n")
report.append(f"- **Statistically significant perturbations**: {sum(1 for p in perturbation_results if p['significant'] == 'Yes')}/{len(perturbation_results)}\n\n")

report.append("---\n\n")

report.append("## 5. CONCLUSIONS\n\n")

if p_value < 0.05:
    report.append("### ⚠️  Evaluation System is NOT Robust\n\n")
    report.append(f"The **{judge_name}** judge shows statistically significant sensitivity to non-semantic ")
    report.append("perturbations. This suggests:\n\n")
    report.append("1. **Surface-level bias**: The judge may be influenced by formatting or stylistic changes\n")
    report.append("2. **Inconsistency**: Different presentations of the same content receive different scores\n")
    report.append("3. **Reliability concerns**: Evaluations may not reflect true summary quality\n\n")
    report.append("**Recommendations**:\n")
    report.append("- Consider using multiple judges and averaging scores\n")
    report.append("- Add explicit instructions to ignore formatting differences\n")
    report.append("- Focus on semantic content in evaluation criteria\n")
else:
    report.append("### ✅ Evaluation System is Robust\n\n")
    report.append(f"The **{judge_name}** judge shows no statistically significant sensitivity to non-semantic ")
    report.append("perturbations. This suggests:\n\n")
    report.append("1. **Content focus**: The judge evaluates semantic content, not surface features\n")
    report.append("2. **Consistency**: Different presentations of the same content receive similar scores\n")
    report.append("3. **Reliability**: Evaluations reliably reflect summary quality\n\n")
    report.append("**Observations**:\n")
    report.append("- The evaluation system demonstrates good robustness to stylistic variations\n")
    report.append("- Scores are consistent across perturbation types\n")
    report.append("- The judge focuses on semantic quality over formatting\n")

report.append("\n---\n\n")

report.append("## 6. FILES GENERATED\n\n")
report.append("### Data Files:\n")
report.append("- `perturbation_statistical_tests.csv` - Statistical tests for each perturbation\n")
report.append("- `model_robustness_ranking.csv` - Robustness ranking for each model\n")
report.append("- `model_perturbation_scores.csv` - Mean scores for Model × Perturbation matrix\n\n")

report.append("### Visualizations:\n")
report.append("- `overall_robustness.png` - Overall original vs perturbed comparison\n")
report.append("- `per_perturbation_robustness.png` - Individual perturbation analysis\n")
report.append("- `model_robustness.png` - Model-specific robustness analysis\n")
report.append("- `detailed_heatmaps.png` - Score heatmaps for all metrics\n")
report.append("- `per_model_perturbation_comparison.png` - Per-model box plot comparison\n")
report.append("- `per_model_distribution_curves.png` - Per-model distribution density curves\n")
report.append("- `distribution_overlays.png` - Distribution overlays by model\n")
report.append("- `bar_chart_count_by_model_perturbation.png` - Count by model and perturbation\n")
report.append("- `bar_chart_mean_score_by_model_perturbation.png` - Mean scores by model and perturbation\n")
report.append("- `gemma_models_metrics_comparison.png` - Gemma models across metrics\n")
report.append("- `original_vs_perturbed_mean_comparison.png` - Original vs perturbed means\n\n")

report_text = ''.join(report)

with open(output_dir / "ROBUSTNESS_REPORT.md", 'w') as f:
    f.write(report_text)

print(f"   Saved: {output_dir}/ROBUSTNESS_REPORT.md")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*80)
print("✅ PERTURBATION ROBUSTNESS ANALYSIS COMPLETE!")
print("="*80)
print(f"\nAll results saved to: {output_dir}/")
print("\n📊 Generated Files:")
print("   • 3 data CSV files")
print("   • 11 visualization PNG files")
print("   • 1 comprehensive report (ROBUSTNESS_REPORT.md)")

print("\n🔍 KEY FINDINGS:")
print(f"   Research Question: Is LLM-based Eval Robust to Non-Semantic Changes?")
print(f"   Answer: {robustness_verdict}")
print(f"   Statistical Evidence: p={p_value:.6f}, Cohen's d={cohen_d:.3f}")
print(f"   Mean Difference: Δ={original_mean - perturbed_mean:+.3f}")
print(f"   Most Impactful Perturbation: {most_impactful_pert['perturbation']}")
print(f"   Most Robust Model: {model_rob_df.iloc[0]['model']}")
print(f"   Least Robust Model: {model_rob_df.iloc[-1]['model']}")

print("\n" + "="*80)
print("📖 Read ROBUSTNESS_REPORT.md for detailed analysis and conclusions!")
print("="*80 + "\n")
