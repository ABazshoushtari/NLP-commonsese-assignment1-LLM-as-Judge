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

def format_name(name):
    return MODEL_NAME_MAP.get(name, name)

def generate_plots(judge_filter=None):
    # Paths
    base_dir = '/Users/ali/University/Courses/NLP Commonsense/Assignments/NLP_commonsese_assignment1'
    data_mapping_path = os.path.join(base_dir, 'data/30_docs_wiki_with_all_models_role1.csv')
    eval_results_dir = os.path.join(base_dir, 'evaluation_results')
    output_dir = os.path.join(base_dir, 'evaluation_plots_by_length_original')

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load data mapping (title -> length)
    try:
        mapping_df = pd.read_csv(data_mapping_path)
        # We only need title and length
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

    # Define length order for consistency
    length_order = ['short', 'medium', 'long']

    for file_path in judge_files:
        try:
            filename = os.path.basename(file_path)
            raw_judge_name = filename.replace('judge_', '').replace('_evaluations.csv', '')
            judge_name = format_name(raw_judge_name)
            print(f"Processing judge: {judge_name}")

            # Load evaluation results
            eval_df = pd.read_csv(file_path)

            # Filter for original perturbation
            if 'perturbation' in eval_df.columns:
                eval_df = eval_df[eval_df['perturbation'] == 'original']
            else:
                print(f"Column 'perturbation' not found in {filename}. Skipping.")
                continue

            if eval_df.empty:
                print(f"No 'original' perturbations found for {judge_name}. Skipping.")
                continue

            # Apply name formatting to judged models
            eval_df['model'] = eval_df['model'].apply(format_name)

            # Merge with mapping
            merged_df = pd.merge(eval_df, mapping_df, on='title', how='left')

            # Calculate average score per model and length
            summary_df = merged_df.groupby(['model', 'length'])['overall_score'].mean().reset_index()

            # Ensure 'length' is a categorical type with specific order for plotting
            summary_df['length'] = pd.Categorical(summary_df['length'], categories=length_order, ordered=True)
            summary_df = summary_df.sort_values(['model', 'length'])

            # Plotting
            plt.figure(figsize=(14, 8))
            sns.set_style("whitegrid")
            
            # Use seaborn categorical bar plot
            ax = sns.barplot(
                data=summary_df, 
                x='model', 
                y='overall_score', 
                hue='length', 
                palette='viridis'
            )

            # Add data labels on top of each bar
            for container in ax.containers:
                ax.bar_label(container, fmt='%.2f', padding=3, fontsize=9)

            plt.title(f'Performance Analysis by Document Length\nJudge: {judge_name} (Original Summaries)', fontsize=16, fontweight='bold')
            plt.xlabel('Judged Model', fontsize=12)
            plt.ylabel('Average Overall Score', fontsize=12)
            plt.ylim(0, 5.5) 
            plt.legend(title='Document Length', bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()

            # Save plot
            output_filename = f'judge_{raw_judge_name}_length_analysis_original.png'
            output_path = os.path.join(output_dir, output_filename)
            plt.savefig(output_path)
            plt.close()
            print(f"Saved plot to: {output_path}")

        except Exception as e:
            print(f"Error processing {file_path}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate performance plots for original summaries by document length.')
    parser.add_argument('--judge', type=str, help='Specific judge name to filter (e.g. gpt-4o-mini).')
    args = parser.parse_args()

    generate_plots(args.judge)
