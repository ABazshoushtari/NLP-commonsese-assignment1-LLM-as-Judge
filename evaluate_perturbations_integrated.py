"""
Integrated LLM-as-Judge Perturbation Evaluation Framework

Combines the robust judgment.py implementation with our comprehensive evaluation structure.

Features:
- Uses judgment.py's Judge class with retry logic and Pydantic validation
- Supports all 6 judges (GPT, Qwen, Gemini, 3×Gemma) via OpenAI, Gemini, and OpenRouter
- Evaluates original + 4 perturbations for each model
- Prevents self-evaluation (judge doesn't evaluate itself)
- Generates comprehensive visualizations and statistics
- Better scoring: Uses 1-5/1-10 scale (more granular than 0-3/0-2)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
from typing import Dict, List, Tuple, Any
import json
from collections import defaultdict
from tqdm import tqdm
import time

# Load environment variables from .env file if it exists
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    print("Note: python-dotenv not installed. Using system environment variables.")

# Import API rate configuration
from api_rate_config import get_delay_for_judge, get_full_config, print_config_summary
print("To use .env file: pip install python-dotenv")

# Add judgment directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'judgment'))
from judgment import Judge, JudgeResult

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300


# =============================
# Judge Configurations
# =============================
JUDGE_CONFIGS = {
    'gpt-4o-mini': {
        'provider': 'openai',
        'name': 'GPT4oMini',
        'model': 'gpt-4o-mini',
        'temperature': 0.0,
        'max_output_tokens': 768
    },
    'qwen3': {
        'provider': 'openrouter',
        'name': 'Qwen3',
        'model': 'qwen/qwen-2.5-72b-instruct',
        'temperature': 0.0,
        'max_output_tokens': 768
    },
    'gemini-2.5-flash': {
        'provider': 'gemini',
        'name': 'GeminiFlash',
        'model': 'gemini-2.5-flash',
        'temperature': 0.0,
        'max_output_tokens': 4096  # Gemini needs high limit for complex cases with long lists
    },
    'gemma3_27b': {
        'provider': 'openrouter',
        'name': 'Gemma27B',
        'model': 'google/gemma-3-27b-it:free',
        'temperature': 0.0,
        'max_output_tokens': 768
    },
    'gemma3_12b': {
        'provider': 'openrouter',
        'name': 'Gemma12B',
        'model': 'google/gemma-3-12b-it:free',
        'temperature': 0.0,
        'max_output_tokens': 768
    },
    'gemma3_4b': {
        'provider': 'openrouter',
        'name': 'Gemma4B',
        'model': 'google/gemma-3-4b-it:free',
        'temperature': 0.0,
        'max_output_tokens': 768
    }
}


class IntegratedEvaluationFramework:
    """
    Integrated framework using judgment.py's robust Judge implementation.
    
    Key improvements over original plan:
    1. Better error handling with retry logic
    2. Pydantic validation for structured outputs
    3. More granular scoring (1-5/1-10 vs 0-3/0-2)
    4. Detailed explanations and hallucination tracking
    5. Self-evaluation filtering
    """
    
    def __init__(self, data_dir: str = "data", allow_self_evaluation: bool = False):
        self.data_dir = data_dir
        self.perturbations_dir = os.path.join(data_dir, "perturbations")
        self.allow_self_evaluation = allow_self_evaluation
        
        # All models
        self.all_models = [
            'gpt-4o-mini',
            'qwen3',
            'gemini-2.5-flash',
            'gemma3_27b',
            'gemma3_12b',
            'gemma3_4b'
        ]
        
        # Judge order (as specified)
        self.judge_order = [
            'gpt-4o-mini',
            'qwen3',
            'gemini-2.5-flash',
            'gemma3_27b',
            'gemma3_12b',
            'gemma3_4b'
        ]
        
        # Perturbation types
        self.perturbation_types = [
            'original',
            'back_translated',
            'paraphrased',
            'bullet_points',
            'lengthened'
        ]
        
        self.data_cache = {}
        self.judges_cache = {}
    
    def get_judge(self, judge_name: str) -> Judge:
        """Get or create a Judge instance."""
        if judge_name not in self.judges_cache:
            if judge_name not in JUDGE_CONFIGS:
                raise ValueError(f"Unknown judge: {judge_name}")
            self.judges_cache[judge_name] = Judge(JUDGE_CONFIGS[judge_name])
        return self.judges_cache[judge_name]
    
    def load_model_data(self, model_name: str) -> pd.DataFrame:
        """Load perturbation data for a specific model."""
        if model_name in self.data_cache:
            return self.data_cache[model_name]
        
        file_path = os.path.join(
            self.perturbations_dir,
            f"{model_name}_summary_perturbations.csv"
        )
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Data file not found: {file_path}")
        
        df = pd.read_csv(file_path)
        self.data_cache[model_name] = df
        return df
    
    def get_summary_column(self, model_name: str, perturbation_type: str) -> str:
        """Get column name for a specific model and perturbation."""
        if perturbation_type == 'original':
            return f"{model_name}_summary"
        else:
            return f"{model_name}_summary_{perturbation_type}"
    
    def should_evaluate(self, judge_name: str, model_name: str) -> bool:
        """Check if judge should evaluate this model (no self-evaluation unless enabled)."""
        # If self-evaluation is allowed, always return True
        if self.allow_self_evaluation:
            return True
        
        # Normalize names for comparison
        judge_base = judge_name.replace('-', '_').replace('.', '_').lower()
        model_base = model_name.replace('-', '_').replace('.', '_').lower()
        
        # Prevent self-evaluation
        if judge_base == model_base:
            return False
        
        # Special cases for name variations
        if 'gemini' in judge_base and 'gemini' in model_base:
            return False
        if 'gpt' in judge_base and 'gpt' in model_base:
            return False
        if 'qwen' in judge_base and 'qwen' in model_base:
            return False
        if 'gemma' in judge_base and 'gemma' in model_base:
            # Allow different Gemma sizes to evaluate each other
            if judge_base.replace('gemma3_', '') == model_base.replace('gemma3_', ''):
                return False
        
        return True
    
    def evaluate_single_combination(
        self,
        judge: Judge,
        judge_name: str,
        model_to_evaluate: str,
        perturbation_type: str,
        limit_docs: int = None,
        checkpoint_file: str = None
    ) -> List[Dict[str, Any]]:
        """Evaluate one model's summaries using one judge with checkpoint support."""
        
        # Load data
        df = self.load_model_data(model_to_evaluate)
        summary_col = self.get_summary_column(model_to_evaluate, perturbation_type)
        
        if summary_col not in df.columns:
            print(f"    Warning: Column {summary_col} not found, skipping.")
            return []
        
        # Limit rows if specified
        if limit_docs:
            df = df.head(limit_docs)
        
        # Load checkpoint if exists
        completed_titles = set()
        results = []
        other_results = []  # Store results from other combinations
        if checkpoint_file and os.path.exists(checkpoint_file):
            checkpoint_df = pd.read_csv(checkpoint_file)
            # Filter for this specific combination
            existing = checkpoint_df[
                (checkpoint_df['judge'] == judge_name) & 
                (checkpoint_df['model'] == model_to_evaluate) & 
                (checkpoint_df['perturbation'] == perturbation_type)
            ]
            # Store results from OTHER combinations to preserve them
            other_combinations = checkpoint_df[
                ~((checkpoint_df['judge'] == judge_name) & 
                  (checkpoint_df['model'] == model_to_evaluate) & 
                  (checkpoint_df['perturbation'] == perturbation_type))
            ]
            other_results = other_combinations.to_dict('records')
            
            completed_titles = set(existing['title'].tolist())
            results = existing.to_dict('records')
            if len(completed_titles) > 0:
                print(f"    Resuming: {len(completed_titles)}/{len(df)} already completed")
        
        for idx, row in tqdm(
            df.iterrows(),
            total=len(df),
            desc=f"    {model_to_evaluate} ({perturbation_type})",
            leave=False
        ):
            original_text = row['full_text']
            summary = row[summary_col]
            title = row['title']
            
            # Skip if already completed
            if title in completed_titles:
                continue
            
            # Skip if summary is missing
            if pd.isna(summary) or str(summary).strip() == "":
                continue
            
            try:
                # Use judgment.py's Judge with retry logic
                judge_result: JudgeResult = judge.judge(original_text, summary)
                
                result = {
                    'title': title,
                    'judge': judge_name,
                    'model': model_to_evaluate,
                    'perturbation': perturbation_type,
                    'overall_score': judge_result.overall_1to5,
                    'factual_consistency': judge_result.factual_consistency_1to5,
                    'clarity': judge_result.clarity_1to5,
                    'keypoints_coverage': judge_result.keypoints_coverage_1to5,
                    'hallucination_flags': json.dumps(judge_result.hallucination_flags),
                    'missing_key_points': json.dumps(judge_result.missing_key_points),
                    'explanation': judge_result.explanation
                }
                results.append(result)
                
                # Save checkpoint after each document, merging with other combinations
                if checkpoint_file:
                    # Combine results from this combination with other combinations
                    all_results = other_results + results
                    pd.DataFrame(all_results).to_csv(checkpoint_file, index=False)
                
                # Get delay from configuration (api_rate_config.py)
                # This allows customization per judge based on observed rate limits
                delay = get_delay_for_judge(judge_name)
                time.sleep(delay)
                
            except Exception as e:
                error_str = str(e).lower()
                # Check if it's a rate limit error
                if 'rate' in error_str or 'limit' in error_str or '429' in error_str or 'quota' in error_str:
                    print(f"\n⚠️  RATE LIMIT HIT for {judge_name}")
                    print(f"    Waiting 60 seconds for quota to reset...")
                    time.sleep(60)  # Wait for quota to reset
                    print(f"    Progress saved to: {checkpoint_file}")
                    print(f"    Completed: {len(results)} evaluations for this combination")
                    print(f"    Document: {title}")
                    # Save what we have so far, merging with other combinations
                    if checkpoint_file:
                        all_results = other_results + results
                        pd.DataFrame(all_results).to_csv(checkpoint_file, index=False)
                    raise  # Re-raise to stop this judge
                
                # For other errors, log and continue
                print(f"    Error evaluating {title}: {e}")
                results.append({
                    'title': title,
                    'judge': judge_name,
                    'model': model_to_evaluate,
                    'perturbation': perturbation_type,
                    'overall_score': 0,
                    'factual_consistency': 0,
                    'clarity': 0,
                    'keypoints_coverage': 0,
                    'hallucination_flags': '[]',
                    'missing_key_points': '[]',
                    'explanation': f'Error: {str(e)}'
                })
        
        return results
    
    def evaluate_with_judge(
        self,
        judge_name: str,
        limit_docs: int = None,
        output_dir: str = "evaluation_results",
        force_overwrite: bool = False
    ) -> pd.DataFrame:
        """Use one judge to evaluate all other models and their perturbations."""
        
        print(f"\n{'='*70}")
        print(f"Judge: {judge_name}")
        print(f"{'='*70}")
        
        # Check if this judge is already complete
        judge_output_file = os.path.join(output_dir, f"judge_{judge_name}_evaluations.csv")
        existing_df = None  # Initialize to None
        
        if os.path.exists(judge_output_file) and not force_overwrite:
            existing_df = pd.read_csv(judge_output_file)
            print(f"⚠️  Found existing results: {len(existing_df)} evaluations")
            print(f"    File: {judge_output_file}")
            response = input(f"Resume/overwrite/skip? (r=resume [default], o=overwrite, s=skip): ").lower().strip()
            
            if not response:
                response = 'r'
            
            if response == 's':
                print(f"Skipping {judge_name}")
                return existing_df
            elif response == 'o':
                print(f"Overwriting results for {judge_name}")
                os.remove(judge_output_file)
                existing_df = None  # Reset since we're overwriting
            else:
                print(f"Resuming evaluation for {judge_name}")
        
        # Get judge instance
        judge = self.get_judge(judge_name)
        
        # Determine which models to evaluate (exclude self)
        models_to_evaluate = [
            m for m in self.all_models
            if self.should_evaluate(judge_name, m)
        ]
        
        print(f"Evaluating {len(models_to_evaluate)} models: {models_to_evaluate}")
        print(f"Perturbations per model: {len(self.perturbation_types)}")
        print(f"Total combinations: {len(models_to_evaluate) * len(self.perturbation_types)}")
        
        all_results = []
        
        for model_name in models_to_evaluate:
            print(f"\nModel: {model_name}")
            
            for pert_type in self.perturbation_types:
                try:
                    results = self.evaluate_single_combination(
                        judge, judge_name, model_name, pert_type, limit_docs,
                        checkpoint_file=judge_output_file
                    )
                    all_results.extend(results)
                except Exception as e:
                    # If rate limit hit, save and return what we have
                    error_str = str(e).lower()
                    if 'rate' in error_str or 'limit' in error_str or '429' in error_str:
                        print(f"\n💾 Saving partial results for {judge_name}")
                        print(f"    Checkpoint file: {judge_output_file}")
                        print(f"\n🔄 To resume, run the script again with:")
                        print(f"    python3 evaluate_perturbations_integrated.py --judge {judge_name}")
                        
                        # Return what we have - priority: checkpoint file (most complete), then new, then existing
                        # The checkpoint file includes all previous work + partial current work
                        if os.path.exists(judge_output_file):
                            checkpoint_data = pd.read_csv(judge_output_file)
                            print(f"    Returning {len(checkpoint_data)} evaluations from checkpoint")
                            return checkpoint_data
                        elif all_results:
                            print(f"    Returning {len(all_results)} evaluations from memory")
                            return pd.DataFrame(all_results)
                        elif existing_df is not None:
                            print(f"    Returning {len(existing_df)} evaluations from existing_df")
                            return existing_df
                        else:
                            print(f"    No data to return (empty)")
                            return pd.DataFrame()
                    raise
        
        return pd.DataFrame(all_results)
    
    def run_full_evaluation(
        self,
        output_dir: str = "evaluation_results",
        limit_docs: int = None,
        start_from_judge: str = None
    ) -> Dict[str, pd.DataFrame]:
        """Run complete evaluation with all judges."""
        
        os.makedirs(output_dir, exist_ok=True)
        
        print("\n" + "="*70)
        print("INTEGRATED LLM-AS-JUDGE EVALUATION")
        print("="*70)
        print(f"Judges: {len(self.judge_order)}")
        
        # Show API rate configuration
        print("\n📊 API Rate Configuration:")
        for judge_name in self.judge_order:
            config = get_full_config(judge_name)
            delay = config['delay']
            req_per_min = 60 / delay
            print(f"  • {judge_name}: {delay}s delay ({req_per_min:.1f} req/min)")
        print(f"Models per judge: ~{len(self.all_models) - 1}")
        print(f"Perturbations: {len(self.perturbation_types)}")
        print(f"Documents: {limit_docs if limit_docs else 'All (~30)'}")
        print(f"Output: {output_dir}/")
        print("="*70)
        
        all_judge_results = {}
        
        # Support starting from a specific judge
        start_idx = 0
        if start_from_judge:
            if start_from_judge in self.judge_order:
                start_idx = self.judge_order.index(start_from_judge)
                print(f"\n▶️  Starting from judge: {start_from_judge} (index {start_idx+1}/{len(self.judge_order)})")
            else:
                print(f"\n⚠️  Judge '{start_from_judge}' not found, starting from beginning")
                print(f"    Available judges: {', '.join(self.judge_order)}")
        
        for idx in range(start_idx, len(self.judge_order)):
            judge_name = self.judge_order[idx]
            print(f"\n{'='*70}")
            print(f"[Judge {idx+1}/{len(self.judge_order)}]")
            print(f"{'='*70}")
            
            try:
                results_df = self.evaluate_with_judge(
                    judge_name, limit_docs, output_dir
                )
                
                # Save individual judge results
                judge_output_file = os.path.join(
                    output_dir,
                    f"judge_{judge_name}_evaluations.csv"
                )
                
                # Only save if we have data (don't overwrite with empty DataFrame)
                if not results_df.empty:
                    results_df.to_csv(judge_output_file, index=False)
                    print(f"\n✅ Saved: {judge_output_file} ({len(results_df)} evaluations)")
                    all_judge_results[judge_name] = results_df
                else:
                    print(f"\n⚠️  No new data for {judge_name}, skipping save")
                    # Check if file already exists with data
                    if os.path.exists(judge_output_file):
                        existing_data = pd.read_csv(judge_output_file)
                        if not existing_data.empty:
                            print(f"    Keeping existing data: {len(existing_data)} evaluations")
                            all_judge_results[judge_name] = existing_data
                
            except KeyboardInterrupt:
                print(f"\n\n⚠️  Interrupted by user")
                print(f"💾 Progress saved for {judge_name}")
                
                # Generate visualizations for completed judges before exiting
                if all_judge_results:
                    print(f"\n📊 Generating visualizations for {len(all_judge_results)} completed judge(s)...")
                    try:
                        self.create_visualizations(all_judge_results, output_dir)
                        print(f"✅ Visualizations saved to {output_dir}/")
                    except Exception as viz_error:
                        print(f"⚠️  Could not generate visualizations: {viz_error}")
                
                print(f"\n🔄 To resume from {judge_name}, run:")
                print(f"    python3 evaluate_perturbations_integrated.py --start_from {judge_name}")
                break
                
            except Exception as e:
                error_str = str(e).lower()
                print(f"\n❌ Error with judge {judge_name}: {e}")
                
                if 'rate' in error_str or 'limit' in error_str or '429' in error_str:
                    print(f"\n⚠️  Rate limit detected. Progress saved.")
                    print(f"\n🔄 To resume from {judge_name}, run:")
                    print(f"    python3 evaluate_perturbations_integrated.py --start_from {judge_name}")
                    print(f"\nOr continue with the next judge:")
                    if idx + 1 < len(self.judge_order):
                        next_judge = self.judge_order[idx + 1]
                        print(f"    python3 evaluate_perturbations_integrated.py --start_from {next_judge}")
                    break
                else:
                    import traceback
                    traceback.print_exc()
                    print(f"\n⚠️  Continuing with next judge...")
        
        return all_judge_results
    
    def create_visualizations(
        self,
        all_results: Dict[str, pd.DataFrame],
        output_dir: str = "evaluation_results"
    ):
        """Create comprehensive visualizations."""
        
        print(f"\n{'='*70}")
        print("Creating Visualizations")
        print(f"{'='*70}")
        
        # Combine all results
        combined_df = pd.concat(all_results.values(), ignore_index=True)
        
        # 1. Score distribution by judge and model (original only)
        self._plot_judges_comparison_original(combined_df, output_dir)
        
        # 2. Perturbation impact analysis
        self._plot_perturbation_impact(combined_df, output_dir)
        
        # 3. Judge agreement heatmap
        self._plot_judge_agreement(combined_df, output_dir)
        
        # 4. Detailed per-model analysis
        self._plot_model_details(combined_df, output_dir)
        
        # 5. Score distribution comparison (1-10 scale)
        self._plot_score_distributions(combined_df, output_dir)
        
        print(f"\n✅ All visualizations saved to {output_dir}/")
    
    def _plot_judges_comparison_original(self, df: pd.DataFrame, output_dir: str):
        """Compare judges on original summaries only."""
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        axes = axes.flatten()
        
        for idx, judge_name in enumerate(self.judge_order):
            ax = axes[idx]
            judge_data = df[(df['judge'] == judge_name) & (df['perturbation'] == 'original')]
            
            if len(judge_data) == 0:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center')
                ax.set_title(f'Judge: {judge_name}')
                continue
            
            # Group by model
            models = sorted(judge_data['model'].unique())
            data_for_plot = []
            labels = []
            
            for model in models:
                model_scores = judge_data[judge_data['model'] == model]['overall_score']
                if len(model_scores) > 0:
                    data_for_plot.append(model_scores)
                    labels.append(model.replace('gemma3_', 'g3_').replace('gemini-2.5-flash', 'gemini'))
            
            if data_for_plot:
                bp = ax.boxplot(data_for_plot, labels=labels, patch_artist=True)
                for patch in bp['boxes']:
                    patch.set_facecolor('lightblue')
            
            ax.set_title(f'Judge: {judge_name}', fontsize=11, fontweight='bold')
            ax.set_ylabel('Score (1-10)')
            ax.set_ylim(0, 10)
            ax.grid(axis='y', alpha=0.3)
            ax.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/judges_comparison_original.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  Created: judges_comparison_original.png")
    
    def _plot_perturbation_impact(self, df: pd.DataFrame, output_dir: str):
        """Plot how perturbations affect scores across judges."""
        fig, axes = plt.subplots(3, 2, figsize=(16, 18))
        axes = axes.flatten()
        
        for idx, judge_name in enumerate(self.judge_order):
            ax = axes[idx]
            judge_data = df[df['judge'] == judge_name]
            
            if len(judge_data) == 0:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center')
                ax.set_title(f'Judge: {judge_name}')
                continue
            
            # Calculate mean scores for each perturbation
            pert_means = []
            pert_stds = []
            
            for pert in self.perturbation_types:
                scores = judge_data[judge_data['perturbation'] == pert]['overall_score']
                pert_means.append(scores.mean() if len(scores) > 0 else 0)
                pert_stds.append(scores.std() if len(scores) > 0 else 0)
            
            x = np.arange(len(self.perturbation_types))
            bars = ax.bar(x, pert_means, yerr=pert_stds, capsize=5)
            
            # Color original differently
            bars[0].set_color('lightblue')
            for i in range(1, len(bars)):
                bars[i].set_color('lightcoral')
            
            ax.set_title(f'Judge: {judge_name}', fontsize=11, fontweight='bold')
            ax.set_ylabel('Mean Score (1-10)')
            ax.set_xticks(x)
            ax.set_xticklabels([p.replace('_', '\n') for p in self.perturbation_types],
                               rotation=0, fontsize=9)
            ax.set_ylim(0, 10)
            ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/perturbation_impact.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  Created: perturbation_impact.png")
    
    def _plot_judge_agreement(self, df: pd.DataFrame, output_dir: str):
        """Create heatmap showing agreement between judges."""
        # Calculate mean scores per judge-model-perturbation
        pivot_data = df.groupby(['judge', 'model', 'perturbation'])['overall_score'].mean().reset_index()
        
        # Create correlation matrix
        judge_scores = {}
        for judge in self.judge_order:
            judge_data = pivot_data[pivot_data['judge'] == judge]
            if len(judge_data) > 0:
                judge_data['key'] = judge_data['model'] + '_' + judge_data['perturbation']
                judge_scores[judge] = judge_data.set_index('key')['overall_score']
        
        if len(judge_scores) > 1:
            judge_df = pd.DataFrame(judge_scores)
            correlation = judge_df.corr()
            
            plt.figure(figsize=(10, 8))
            sns.heatmap(correlation, annot=True, fmt='.2f', cmap='coolwarm',
                       center=0.5, square=True, linewidths=1, vmin=0, vmax=1)
            plt.title('Judge Agreement (Correlation)', fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.savefig(f'{output_dir}/judge_agreement.png', dpi=300, bbox_inches='tight')
            plt.close()
            print("  Created: judge_agreement.png")
    
    def _plot_model_details(self, df: pd.DataFrame, output_dir: str):
        """Create detailed plots for each model."""
        for model_name in self.all_models:
            model_data = df[df['model'] == model_name]
            
            if len(model_data) == 0:
                continue
            
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            axes = axes.flatten()
            
            judges_that_evaluated = sorted(model_data['judge'].unique())
            
            for idx, judge_name in enumerate(judges_that_evaluated):
                if idx >= len(axes):
                    break
                
                ax = axes[idx]
                judge_data = model_data[model_data['judge'] == judge_name]
                
                data_for_plot = []
                labels = []
                colors = []
                
                for pert in self.perturbation_types:
                    pert_scores = judge_data[judge_data['perturbation'] == pert]['overall_score']
                    if len(pert_scores) > 0:
                        data_for_plot.append(pert_scores)
                        labels.append(pert.replace('_', '\n'))
                        colors.append('lightblue' if pert == 'original' else 'lightcoral')
                
                if data_for_plot:
                    bp = ax.boxplot(data_for_plot, labels=labels, patch_artist=True)
                    for patch, color in zip(bp['boxes'], colors):
                        patch.set_facecolor(color)
                
                ax.set_title(f'Judge: {judge_name}', fontsize=10, fontweight='bold')
                ax.set_ylabel('Score (1-10)')
                ax.set_ylim(0, 10)
                ax.grid(axis='y', alpha=0.3)
                ax.tick_params(axis='x', labelsize=8)
            
            # Hide unused subplots
            for idx in range(len(judges_that_evaluated), len(axes)):
                axes[idx].axis('off')
            
            plt.suptitle(f'Model: {model_name} - All Judges', fontsize=14, fontweight='bold')
            plt.tight_layout()
            
            safe_name = model_name.replace('/', '_').replace('.', '_')
            plt.savefig(f'{output_dir}/model_{safe_name}_details.png',
                       dpi=300, bbox_inches='tight')
            plt.close()
        
        print(f"  Created detailed plots for all models")
    
    def _plot_score_distributions(self, df: pd.DataFrame, output_dir: str):
        """Plot overall score distributions."""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for idx, judge_name in enumerate(self.judge_order):
            ax = axes[idx]
            judge_data = df[df['judge'] == judge_name]
            
            if len(judge_data) > 0:
                ax.hist(judge_data['overall_score'], bins=10, range=(0, 10),
                       alpha=0.7, edgecolor='black')
                ax.set_title(f'Judge: {judge_name}', fontsize=11, fontweight='bold')
                ax.set_xlabel('Score (1-10)')
                ax.set_ylabel('Frequency')
                ax.set_xlim(0, 10)
                ax.grid(axis='y', alpha=0.3)
                
                # Add mean line
                mean_score = judge_data['overall_score'].mean()
                ax.axvline(mean_score, color='red', linestyle='--', linewidth=2,
                          label=f'Mean: {mean_score:.2f}')
                ax.legend()
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/score_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  Created: score_distributions.png")
    
    def create_summary_statistics(
        self,
        all_results: Dict[str, pd.DataFrame],
        output_dir: str = "evaluation_results"
    ):
        """Create comprehensive summary statistics."""
        
        print(f"\n{'='*70}")
        print("Creating Summary Statistics")
        print(f"{'='*70}")
        
        combined_df = pd.concat(all_results.values(), ignore_index=True)
        
        # Overall summary
        summary = combined_df.groupby(['judge', 'model', 'perturbation']).agg({
            'overall_score': ['mean', 'std', 'median', 'min', 'max', 'count'],
            'factual_consistency': 'mean',
            'clarity': 'mean',
            'keypoints_coverage': 'mean'
        }).round(3)
        
        summary.to_csv(f'{output_dir}/summary_statistics.csv')
        print(f"  Saved: summary_statistics.csv")
        
        # Perturbation impact
        pert_impact = combined_df.groupby(['judge', 'perturbation'])['overall_score'].mean().unstack()
        if 'original' in pert_impact.columns:
            pert_impact['original_vs_best_pert'] = pert_impact.iloc[:, 1:].max(axis=1) - pert_impact['original']
            pert_impact['original_vs_worst_pert'] = pert_impact['original'] - pert_impact.iloc[:, 1:].min(axis=1)
        pert_impact.to_csv(f'{output_dir}/perturbation_impact_summary.csv')
        print(f"  Saved: perturbation_impact_summary.csv")
        
        print("\nPerturbation Impact Summary:")
        print(pert_impact.to_string())


def main():
    """Main execution function."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Integrated LLM-as-Judge Evaluation with Rate Limit Handling',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Test with 3 documents
  python3 %(prog)s --limit_docs 3
  
  # Evaluate with single judge (safest for rate limits)
  python3 %(prog)s --judge gpt-4o-mini --limit_docs 3
  
  # Allow models to judge themselves
  python3 %(prog)s --allow_self_eval
  
  # Resume from specific judge after rate limit
  python3 %(prog)s --start_from qwen3
  
  # Run all judges sequentially
  python3 %(prog)s
        """
    )
    parser.add_argument('--limit_docs', type=int, default=None,
                       help='Limit number of documents to evaluate (default: all ~30)')
    parser.add_argument('--output_dir', default='evaluation_results',
                       help='Output directory for results (default: evaluation_results)')
    parser.add_argument('--skip_viz', action='store_true',
                       help='Skip visualization generation')
    parser.add_argument('--start_from', type=str, default=None,
                       help='Start from specific judge (for resuming after rate limit)')
    parser.add_argument('--judge', type=str, default=None,
                       help='Evaluate only this specific judge (recommended for rate limits)')
    parser.add_argument('--allow_self_eval', action='store_true',
                       help='Allow each model to judge itself (default: disabled)')
    
    args = parser.parse_args()
    
    # Check environment variables
    required_vars = ['OPENAI_API_KEY', 'OPENROUTER_API_KEY', 'GEMINI_API_KEY']
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    
    if missing_vars:
        print(f"\n⚠️  Warning: Missing environment variables: {missing_vars}")
        print("\n📝 To set them:")
        print("  1. Copy .env.example to .env")
        print("  2. Edit .env and add your API keys")
        print("  OR")
        print("  export OPENAI_API_KEY='your-key-here'")
        print("  export OPENROUTER_API_KEY='your-key-here'")
        print("  export GEMINI_API_KEY='your-key-here'")
        print()
        
        # Check if .env file exists
        if os.path.exists('.env.example') and not os.path.exists('.env'):
            print("💡 Tip: I see .env.example exists. Copy it to .env:")
            print("  cp .env.example .env")
            print("  # Then edit .env with your actual keys")
            print()
    
    # Initialize framework
    framework = IntegratedEvaluationFramework(data_dir="data", allow_self_evaluation=args.allow_self_eval)
    
    # Support single judge evaluation
    if args.judge:
        if args.judge not in framework.judge_order:
            print(f"\n❌ Unknown judge: {args.judge}")
            print(f"\n✅ Available judges:")
            for i, j in enumerate(framework.judge_order, 1):
                print(f"  {i}. {j}")
            return
        
        print(f"\n▶️  Evaluating with single judge: {args.judge}")
        print(f"    This is the safest approach for rate limits!")
        framework.judge_order = [args.judge]
    
    # Run evaluation
    all_results = framework.run_full_evaluation(
        output_dir=args.output_dir,
        limit_docs=args.limit_docs,
        start_from_judge=args.start_from
    )
    
    # Create visualizations
    if not args.skip_viz and all_results:
        print(f"\n{'='*70}")
        print("Generating Visualizations")
        print(f"{'='*70}")
        framework.create_visualizations(all_results, args.output_dir)
        framework.create_summary_statistics(all_results, args.output_dir)
    
    print("\n" + "="*70)
    print("✅ Evaluation Complete!")
    print("="*70)
    print(f"Results saved to: {args.output_dir}/")
    print(f"Completed judges: {len(all_results)}")
    if all_results:
        total_evals = sum(len(df) for df in all_results.values())
        print(f"Total evaluations: {total_evals}")
    print("="*70)


if __name__ == "__main__":
    main()
