"""
Compare multiple LLM judges side-by-side.
Shows original vs perturbed scores across all judges in one chart.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import argparse
from pathlib import Path


MODEL_DISPLAY_NAMES = {
    'gpt-4o-mini': 'GPT-4o mini',
    'qwen3': 'Qwen3 Coder',
    'gemini-2.5-flash': 'Gemini 2.5 Flash',
    'gemma3_27b': 'Gemma 3 27B IT',
    'gemma3_12b': 'Gemma 3 12B IT',
    'gemma3_4b': 'Gemma 3 4B IT',
}

JUDGE_DISPLAY_NAMES = {
    'gpt-4o-mini': 'GPT-4o mini',
    'qwen3': 'Qwen 2.5 72B Instruct',
    'gemini-2.5-flash': 'Gemini 2.5 Flash',
    'gemma3_27b': 'Gemma 3 27B IT',
    'gemma3_12b': 'Gemma 3 12B IT',
    'gemma3_4b': 'Gemma 3 4B IT',
}


def get_model_display_name(model_key):
    """Get display name for a model being evaluated"""
    return MODEL_DISPLAY_NAMES.get(model_key, model_key)

def get_judge_display_name(judge_key):
    """Get display name for a judge"""
    return JUDGE_DISPLAY_NAMES.get(judge_key, judge_key)


def load_judge_data(judge_name, results_dir='evaluation_results'):
    """Load evaluation results for a judge."""
    file_path = Path(results_dir) / f'judge_{judge_name}_evaluations.csv'
    if file_path.exists():
        return pd.read_csv(file_path)
    return None


def compare_judges(judges, results_dir='evaluation_results', output_dir='evaluation_results'):
    """Create comparison chart for multiple judges."""
    
    all_data = []
    for judge in judges:
        df = load_judge_data(judge, results_dir)
        if df is not None:
            all_data.append(df)
            print(f"✓ Loaded data for {get_judge_display_name(judge)}")
        else:
            print(f"⚠️  No data found for judge: {judge}")
    
    if not all_data:
        print("❌ No data to compare")
        return
    
    combined = pd.concat(all_data, ignore_index=True)
    
    combined['is_perturbed'] = combined['perturbation'] != 'original'
    summary = combined.groupby(['judge', 'model', 'is_perturbed'])['overall_score'].mean().reset_index()
    
    models = sorted(summary['model'].unique())
    judges_found = sorted(summary['judge'].unique())
    
    fig, ax = plt.subplots(figsize=(18, 10))
    
    x = np.arange(len(models))
    n_judges = len(judges_found)
    width = 0.8 / (n_judges * 2)
    
    colors_original = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    colors_perturbed = ['#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94']
    
    for idx, judge in enumerate(judges_found):
        judge_data = summary[summary['judge'] == judge]
        
        original_scores = []
        perturbed_scores = []
        
        for model in models:
            model_data = judge_data[judge_data['model'] == model]
            orig = model_data[model_data['is_perturbed'] == False]['overall_score']
            pert = model_data[model_data['is_perturbed'] == True]['overall_score']
            
            original_scores.append(orig.values[0] if len(orig) > 0 else 0)
            perturbed_scores.append(pert.values[0] if len(pert) > 0 else 0)
        
        offset_orig = (idx * 2 - n_judges + 0.5) * width
        offset_pert = offset_orig + width
        
        bars_orig = ax.bar(x + offset_orig, original_scores, width, 
                          label=f'{get_judge_display_name(judge)} (Original)', 
                          color=colors_original[idx % len(colors_original)],
                          alpha=0.9,
                          edgecolor='black',
                          linewidth=0.5)
        
        bars_pert = ax.bar(x + offset_pert, perturbed_scores, width,
                          label=f'{get_judge_display_name(judge)} (Perturbed)',
                          color=colors_perturbed[idx % len(colors_perturbed)],
                          alpha=0.9,
                          edgecolor='black',
                          linewidth=0.5)
        
        for bar, score in zip(bars_orig, original_scores):
            if score > 0:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{score:.2f}',
                       ha='center', va='bottom', fontsize=7, fontweight='bold')
        
        for bar, score in zip(bars_pert, perturbed_scores):
            if score > 0:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{score:.2f}',
                       ha='center', va='bottom', fontsize=7, fontweight='bold')
    
    ax.set_xlabel('Models Being Evaluated', fontsize=14, fontweight='bold')
    ax.set_ylabel('Mean Overall Score (1-5)', fontsize=14, fontweight='bold')
    ax.set_title('Judge Comparison: Original vs Perturbed Scores Across Models', 
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels([get_model_display_name(m) for m in models], 
                       rotation=45, ha='right', fontsize=11)
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=10,
             framealpha=0.9, edgecolor='black')
    ax.set_ylim(0, 5.5)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    ax.text(0.99, 0.01, f'Judges: {len(judges_found)} | Models: {len(models)} | Total Comparisons: {len(judges_found) * len(models) * 2}',
            transform=ax.transAxes, ha='right', va='bottom',
            fontsize=9, style='italic', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    output_path = Path(output_dir) / 'judges_comparison_all.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n✅ Comparison chart saved: {output_path}")
    
    print(f"\n{'='*70}")
    print("📊 SUMMARY STATISTICS")
    print(f"{'='*70}")
    print(f"Judges compared: {len(judges_found)}")
    print(f"Models evaluated: {len(models)}")
    print(f"{'='*70}\n")
    
    for judge in judges_found:
        judge_data = summary[summary['judge'] == judge]
        orig_mean = judge_data[judge_data['is_perturbed'] == False]['overall_score'].mean()
        pert_mean = judge_data[judge_data['is_perturbed'] == True]['overall_score'].mean()
        diff = orig_mean - pert_mean
        
        print(f"{get_judge_display_name(judge)}:")
        print(f"   Original Mean:  {orig_mean:.3f}")
        print(f"   Perturbed Mean: {pert_mean:.3f}")
        print(f"   Difference:     {diff:+.3f} {'(⬇️ perturbed lower)' if diff > 0 else '(⬆️ perturbed higher)'}")
        print()
    
    print(f"{'='*70}")


def main():
    parser = argparse.ArgumentParser(
        description='Compare multiple LLM judges side-by-side',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compare 3 main judges
  python3 %(prog)s --judges gpt-4o-mini qwen3 gemini-2.5-flash
  
  # Compare all judges
  python3 %(prog)s --judges gpt-4o-mini qwen3 gemini-2.5-flash gemma3_27b gemma3_12b gemma3_4b
  
  # Compare only Gemma models
  python3 %(prog)s --judges gemma3_27b gemma3_12b gemma3_4b
        """
    )
    parser.add_argument('--judges', nargs='+', 
                       default=['gpt-4o-mini', 'qwen3', 'gemini-2.5-flash'],
                       help='Judges to compare (default: gpt-4o-mini qwen3 gemini-2.5-flash)')
    parser.add_argument('--results_dir', default='evaluation_results',
                       help='Directory with evaluation results')
    parser.add_argument('--output_dir', default='evaluation_results',
                       help='Output directory for comparison chart')
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("LLM JUDGE COMPARISON")
    print("="*70)
    print(f"Comparing {len(args.judges)} judges:\n")
    for judge in args.judges:
        print(f"  • {get_judge_display_name(judge)} ({judge})")
    print("="*70 + "\n")
    
    compare_judges(args.judges, args.results_dir, args.output_dir)
    
    print("\n" + "="*70)
    print("✅ COMPARISON COMPLETE!")
    print("="*70)

if __name__ == '__main__':
    main()
