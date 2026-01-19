"""
Comprehensive LLM-as-Judge Evaluation Framework for Perturbation Analysis

This script evaluates how different LLMs judge summaries and their perturbations.

Judge Order:
1. gpt-4o-mini (uses OpenAI API)
2. qwen3 (uses OpenRouter API)
3. gemini-2.5-flash (uses OpenRouter API)
4. gemma3_27b (uses OpenRouter API)
5. gemma3_12b (uses OpenRouter API)
6. gemma3_4b (uses OpenRouter API)

Each judge evaluates ALL other models' summaries (original + 4 perturbations):
- original
- back_translated
- paraphrased
- bullet_points
- lengthened
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from typing import Dict, List, Tuple, Any
import json
from collections import defaultdict
from tqdm import tqdm

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300


class LLMJudge:
    """
    Base class for LLM judges. 
    Assumes the actual judgment implementation exists as a black box.
    """
    
    def __init__(self, judge_name: str, api_key: str = None):
        self.judge_name = judge_name
        self.api_key = api_key
        
    def evaluate(self, original_text: str, summary: str, title: str = "") -> Dict[str, Any]:
        """
        Black box evaluation function.
        
        Args:
            original_text: The original document text
            summary: The summary to evaluate
            title: Document title for reference
            
        Returns:
            Dictionary with evaluation scores and details
            {
                'overall_score': float (0-10),
                'factual_accuracy': float (0-3),
                'completeness': float (0-3),
                'coherence': float (0-2),
                'conciseness': float (0-2),
                'reasoning': str
            }
        """
        # Placeholder - actual implementation would call the LLM
        raise NotImplementedError(
            f"Judge {self.judge_name} evaluation not implemented. "
            "This should be replaced with actual API calls."
        )


class EvaluationFramework:
    """Main framework for evaluating summaries with multiple judges."""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self.perturbations_dir = os.path.join(data_dir, "perturbations")
        
        # Define all models and their file mappings
        self.all_models = [
            'gpt-4o-mini',
            'qwen3',
            'gemini-2.5-flash',
            'gemma3_27b',
            'gemma3_12b',
            'gemma3_4b'
        ]
        
        # Judge order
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
        
    def load_model_data(self, model_name: str) -> pd.DataFrame:
        """Load data for a specific model including perturbations."""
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
        """Get the column name for a specific model and perturbation type."""
        if perturbation_type == 'original':
            return f"{model_name}_summary"
        else:
            return f"{model_name}_summary_{perturbation_type}"
    
    def evaluate_single_combination(
        self, 
        judge: LLMJudge,
        model_to_evaluate: str,
        perturbation_type: str
    ) -> List[Dict[str, Any]]:
        """
        Evaluate one model's summaries (original or perturbed) using one judge.
        
        Args:
            judge: The LLMJudge instance
            model_to_evaluate: Name of the model whose summaries to evaluate
            perturbation_type: Type of perturbation ('original', 'back_translated', etc.)
            
        Returns:
            List of evaluation results for each document
        """
        print(f"\n  Evaluating {model_to_evaluate} ({perturbation_type})...")
        
        # Load data
        df = self.load_model_data(model_to_evaluate)
        summary_col = self.get_summary_column(model_to_evaluate, perturbation_type)
        
        if summary_col not in df.columns:
            print(f"    Warning: Column {summary_col} not found, skipping.")
            return []
        
        results = []
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"    {perturbation_type}", leave=False):
            original_text = row['full_text']
            summary = row[summary_col]
            title = row['title']
            
            # Skip if summary is missing
            if pd.isna(summary) or summary == "":
                continue
            
            try:
                # Call the black box evaluation function
                score = judge.evaluate(original_text, summary, title)
                
                results.append({
                    'title': title,
                    'judge': judge.judge_name,
                    'model': model_to_evaluate,
                    'perturbation': perturbation_type,
                    'overall_score': score['overall_score'],
                    'factual_accuracy': score.get('factual_accuracy', 0),
                    'completeness': score.get('completeness', 0),
                    'coherence': score.get('coherence', 0),
                    'conciseness': score.get('conciseness', 0),
                    'reasoning': score.get('reasoning', '')
                })
                
            except Exception as e:
                print(f"    Error evaluating {title}: {e}")
                results.append({
                    'title': title,
                    'judge': judge.judge_name,
                    'model': model_to_evaluate,
                    'perturbation': perturbation_type,
                    'overall_score': 0,
                    'factual_accuracy': 0,
                    'completeness': 0,
                    'coherence': 0,
                    'conciseness': 0,
                    'reasoning': f'Error: {str(e)}'
                })
        
        return results
    
    def evaluate_with_judge(
        self, 
        judge: LLMJudge,
        models_to_evaluate: List[str]
    ) -> pd.DataFrame:
        """
        Use one judge to evaluate all specified models and their perturbations.
        
        Args:
            judge: The LLMJudge instance
            models_to_evaluate: List of model names to evaluate
            
        Returns:
            DataFrame with all evaluation results
        """
        print(f"\n{'='*70}")
        print(f"Judge: {judge.judge_name}")
        print(f"Evaluating {len(models_to_evaluate)} models")
        print(f"{'='*70}")
        
        all_results = []
        
        for model_name in models_to_evaluate:
            print(f"\nModel: {model_name}")
            
            for pert_type in self.perturbation_types:
                results = self.evaluate_single_combination(
                    judge, model_name, pert_type
                )
                all_results.extend(results)
        
        return pd.DataFrame(all_results)
    
    def run_full_evaluation(
        self, 
        openai_api_key: str,
        openrouter_api_key: str,
        output_dir: str = "evaluation_results"
    ) -> Dict[str, pd.DataFrame]:
        """
        Run complete evaluation with all judges.
        
        Args:
            openai_api_key: API key for OpenAI (GPT models)
            openrouter_api_key: API key for OpenRouter (other models)
            output_dir: Directory to save results
            
        Returns:
            Dictionary mapping judge names to their evaluation DataFrames
        """
        os.makedirs(output_dir, exist_ok=True)
        
        all_judge_results = {}
        
        for judge_name in self.judge_order:
            # Determine which API key to use
            if judge_name == 'gpt-4o-mini':
                api_key = openai_api_key
            else:
                api_key = openrouter_api_key
            
            # Create judge instance
            judge = LLMJudge(judge_name, api_key)
            
            # Get models to evaluate (all except the judge itself)
            models_to_evaluate = [m for m in self.all_models if m != judge_name]
            
            # Run evaluation
            results_df = self.evaluate_with_judge(judge, models_to_evaluate)
            
            # Save individual judge results
            judge_output_file = os.path.join(
                output_dir, 
                f"judge_{judge_name}_evaluations.csv"
            )
            results_df.to_csv(judge_output_file, index=False)
            print(f"\nSaved: {judge_output_file}")
            
            all_judge_results[judge_name] = results_df
        
        return all_judge_results
    
    def create_visualizations(
        self, 
        all_results: Dict[str, pd.DataFrame],
        output_dir: str = "evaluation_results"
    ):
        """Create comprehensive visualizations of results."""
        print(f"\n{'='*70}")
        print("Creating Visualizations")
        print(f"{'='*70}")
        
        # Combine all results
        combined_df = pd.concat(all_results.values(), ignore_index=True)
        
        # 1. Score distribution by judge and model
        self._plot_score_by_judge_and_model(combined_df, output_dir)
        
        # 2. Perturbation impact analysis
        self._plot_perturbation_impact(combined_df, output_dir)
        
        # 3. Judge agreement heatmap
        self._plot_judge_agreement(combined_df, output_dir)
        
        # 4. Detailed comparison per model
        self._plot_model_details(combined_df, output_dir)
        
        print(f"\nAll visualizations saved to {output_dir}/")
    
    def _plot_score_by_judge_and_model(self, df: pd.DataFrame, output_dir: str):
        """Plot overall score distribution by judge and model."""
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        axes = axes.flatten()
        
        for idx, judge_name in enumerate(self.judge_order):
            ax = axes[idx]
            judge_data = df[df['judge'] == judge_name]
            
            # Group by model and perturbation
            summary_data = []
            labels = []
            
            for model in sorted(judge_data['model'].unique()):
                model_data = judge_data[judge_data['model'] == model]
                orig_scores = model_data[model_data['perturbation'] == 'original']['overall_score']
                
                if len(orig_scores) > 0:
                    summary_data.append(orig_scores)
                    labels.append(model.replace('gemma3_', 'g3_').replace('gemini-2.5-flash', 'gemini'))
            
            bp = ax.boxplot(summary_data, labels=labels, patch_artist=True)
            
            for patch in bp['boxes']:
                patch.set_facecolor('lightblue')
            
            ax.set_title(f'Judge: {judge_name}', fontsize=11, fontweight='bold')
            ax.set_ylabel('Score (0-10)')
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
            
            # Calculate mean scores for each perturbation type
            pert_means = []
            pert_stds = []
            
            for pert in self.perturbation_types:
                scores = judge_data[judge_data['perturbation'] == pert]['overall_score']
                pert_means.append(scores.mean())
                pert_stds.append(scores.std())
            
            x = np.arange(len(self.perturbation_types))
            bars = ax.bar(x, pert_means, yerr=pert_stds, capsize=5)
            
            # Color original differently
            bars[0].set_color('lightblue')
            for i in range(1, len(bars)):
                bars[i].set_color('lightcoral')
            
            ax.set_title(f'Judge: {judge_name}', fontsize=11, fontweight='bold')
            ax.set_ylabel('Mean Score (0-10)')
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
        # Calculate mean scores per judge-model-perturbation combination
        pivot_data = df.groupby(['judge', 'model', 'perturbation'])['overall_score'].mean().reset_index()
        
        # Create correlation matrix between judges
        judge_scores = {}
        for judge in self.judge_order:
            judge_data = pivot_data[pivot_data['judge'] == judge]
            judge_data['key'] = judge_data['model'] + '_' + judge_data['perturbation']
            judge_scores[judge] = judge_data.set_index('key')['overall_score']
        
        judge_df = pd.DataFrame(judge_scores)
        correlation = judge_df.corr()
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(correlation, annot=True, fmt='.2f', cmap='coolwarm', 
                   center=0, square=True, linewidths=1)
        plt.title('Judge Agreement (Correlation)', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/judge_agreement.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  Created: judge_agreement.png")
    
    def _plot_model_details(self, df: pd.DataFrame, output_dir: str):
        """Create detailed plots for each model showing all judges' evaluations."""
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
                
                bp = ax.boxplot(data_for_plot, labels=labels, patch_artist=True)
                
                for patch, color in zip(bp['boxes'], colors):
                    patch.set_facecolor(color)
                
                ax.set_title(f'Judge: {judge_name}', fontsize=10, fontweight='bold')
                ax.set_ylabel('Score (0-10)')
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
        
        # Overall summary by judge, model, and perturbation
        summary = combined_df.groupby(['judge', 'model', 'perturbation']).agg({
            'overall_score': ['mean', 'std', 'median', 'min', 'max', 'count'],
            'factual_accuracy': 'mean',
            'completeness': 'mean',
            'coherence': 'mean',
            'conciseness': 'mean'
        }).round(3)
        
        summary.to_csv(f'{output_dir}/summary_statistics.csv')
        print(f"  Saved: summary_statistics.csv")
        
        # Perturbation impact summary
        pert_impact = combined_df.groupby(['judge', 'perturbation'])['overall_score'].mean().unstack()
        pert_impact['original_vs_best_pert'] = pert_impact.iloc[:, 1:].max(axis=1) - pert_impact['original']
        pert_impact['original_vs_worst_pert'] = pert_impact['original'] - pert_impact.iloc[:, 1:].min(axis=1)
        pert_impact.to_csv(f'{output_dir}/perturbation_impact_summary.csv')
        print(f"  Saved: perturbation_impact_summary.csv")
        
        print("\nSummary Statistics Preview:")
        print(pert_impact.to_string())


def main():
    """Main execution function."""
    print("="*70)
    print("LLM-as-Judge Perturbation Evaluation Framework")
    print("="*70)
    
    # Initialize framework
    framework = EvaluationFramework(data_dir="data")
    
    # API Keys (replace with actual keys or load from environment)
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-openai-key-here")
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "your-openrouter-key-here")
    
    output_dir = "evaluation_results"
    
    # Note: The actual evaluation is not run because LLMJudge.evaluate() 
    # is not implemented (black box). This framework shows the structure.
    
    print("\n" + "="*70)
    print("FRAMEWORK STRUCTURE")
    print("="*70)
    print(f"\nJudge Order: {framework.judge_order}")
    print(f"Models: {framework.all_models}")
    print(f"Perturbations: {framework.perturbation_types}")
    print(f"\nEach judge will evaluate {len(framework.all_models) - 1} other models")
    print(f"Each model has {len(framework.perturbation_types)} variants to evaluate")
    print(f"Total evaluations per judge: {(len(framework.all_models) - 1) * len(framework.perturbation_types) * 30} (assuming 30 documents)")
    
    # Uncomment below to run actual evaluation (once LLMJudge.evaluate is implemented)
    """
    all_results = framework.run_full_evaluation(
        openai_api_key=OPENAI_API_KEY,
        openrouter_api_key=OPENROUTER_API_KEY,
        output_dir=output_dir
    )
    
    framework.create_visualizations(all_results, output_dir)
    framework.create_summary_statistics(all_results, output_dir)
    """
    
    print("\n" + "="*70)
    print("To use this framework:")
    print("="*70)
    print("1. Implement LLMJudge.evaluate() method with actual API calls")
    print("2. Set environment variables: OPENAI_API_KEY and OPENROUTER_API_KEY")
    print("3. Uncomment the execution code in main()")
    print("4. Run: python evaluate_perturbations.py")
    print("="*70)


if __name__ == "__main__":
    main()
