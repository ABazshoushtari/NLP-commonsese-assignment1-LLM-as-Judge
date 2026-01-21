import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import argparse
import glob

# Model Name Mapping for Publication-Ready Figures
MODEL_NAME_MAP = {
    'gpt-4o-mini': 'GPT-4o Mini',
    'qwen3': 'Qwen3 Coder',
    'gemma3_4b': 'Gemma 3-4B',
    'gemma3_12b': 'Gemma 3-12B',
    'gemma3_27b': 'Gemma 3-27B',
    'gemini-2.5-flash': 'Gemini 2.5 Flash'
}

PERTURBATIONS = ['back_translated', 'paraphrased', 'bullet_points', 'lengthened']

def format_name(name):
    return MODEL_NAME_MAP.get(name, name)

def generate_perturbation_plots(judge_filter=None):
    # Paths
    base_dir = '/Users/ali/University/Courses/NLP Commonsense/Assignments/NLP_commonsese_assignment1'
    data_mapping_path = os.path.join(base_dir, 'data/30_docs_wiki_with_all_models_role1.csv')
    eval_results_dir = os.path.join(base_dir, 'evaluation_results')
    output_dir = os.path.join(base_dir, 'evaluation_plots_by_perturbation_length')

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load data mapping (title -> length)
    try:
        mapping_df = pd.read_csv(data_mapping_path)
        mapping_df = mapping_df[['title', 'length']].drop_duplicates()
        print(f"Loaded mapping from {data_mapping_path}")
    except Exception as e:
        print(f"Error loading mapping file: {e}")
        return

    # 2. Identify judge files
    if judge_filter:
        pattern = os.path.join(eval_results_dir, f'judge_{judge_filter}_evaluations.csv')
    else:
        pattern = os.path.join(eval_results_dir, 'judge_*_evaluations.csv')
    
    judge_files = glob.glob(pattern)

    if not judge_files:
        print(f"No judge files found matching: {pattern}")
        return

    # Define length order
    length_order = ['short', 'medium', 'long']

    for file_path in judge_files:
        try:
            filename = os.path.basename(file_path)
            raw_judge_name = filename.replace('judge_', '').replace('_evaluations.csv', '')
            judge_name = format_name(raw_judge_name)
            print(f"Processing judge: {judge_name}")

            # Load evaluation results
            eval_df = pd.read_csv(file_path)

            # Filter for perturbations of interest
            if 'perturbation' in eval_df.columns:
                eval_df = eval_df[eval_df['perturbation'].isin(PERTURBATIONS)]
            else:
                print(f"Column 'perturbation' not found in {filename}. Skipping.")
                continue

            if eval_df.empty:
                print(f"No specified perturbations found for {judge_name}. Skipping.")
                continue

            # Merge with mapping
            merged_df = pd.merge(eval_df, mapping_df, on='title', how='left')

            # Get list of judged models in this file
            judged_models = merged_df['model'].unique()

            for model in judged_models:
                model_df = merged_df[merged_df['model'] == model].copy()
                formal_model_name = format_name(model)
                
                # Calculate average score per length and perturbation
                summary_df = model_df.groupby(['length', 'perturbation'])['overall_score'].mean().reset_index()

                # Ensure order
                summary_df['length'] = pd.Categorical(summary_df['length'], categories=length_order, ordered=True)
                summary_df = summary_df.sort_values(['length', 'perturbation'])

                # Plotting
                plt.figure(figsize=(12, 7))
                sns.set_style("whitegrid")
                
                ax = sns.barplot(
                    data=summary_df, 
                    x='length', 
                    y='overall_score', 
                    hue='perturbation', 
                    palette='muted'
                )

                # Add data labels
                for container in ax.containers:
                    ax.bar_label(container, fmt='%.2f', padding=3, fontsize=9)

                plt.title(f'Perturbation Robustness Analysis by Document Length\nJudge: {judge_name} | Judged Model: {formal_model_name}', fontsize=14, fontweight='bold')
                plt.xlabel('Document Length Category', fontsize=12)
                plt.ylabel('Average Overall Score', fontsize=12)
                plt.ylim(0, 5.5)
                plt.legend(title='Perturbation Type', bbox_to_anchor=(1.05, 1), loc='upper left')
                plt.tight_layout()

                # Save plot
                output_filename = f'judge_{raw_judge_name}_judged_{model}_perturbation_analysis.png'
                output_path = os.path.join(output_dir, output_filename)
                plt.savefig(output_path)
                plt.close()
                print(f"Saved plot: {output_filename}")

        except Exception as e:
            print(f"Error processing {file_path}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate performance plots for perturbed summaries by document length.')
    parser.add_argument('--judge', type=str, help='Specific judge name to filter (e.g. gpt-4o-mini).')
    args = parser.parse_args()

    generate_perturbation_plots(args.judge)
