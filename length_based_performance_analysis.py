import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import argparse
import glob

def generate_plots(judge_filter=None):
    # Paths
    base_dir = '/Users/ali/University/Courses/NLP Commonsense/Assignments/NLP_commonsese_assignment1'
    data_mapping_path = os.path.join(base_dir, 'data/30_docs_wiki_with_all_models_role1.csv')
    eval_results_dir = os.path.join(base_dir, 'evaluation_results')
    output_dir = os.path.join(base_dir, 'evaluation_plots_by_length')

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
        # List files in dir to debug
        print(f"Files in {eval_results_dir}: {os.listdir(eval_results_dir)}")
        return

    # Define length order for consistency
    length_order = ['short', 'medium', 'long']

    for file_path in judge_files:
        try:
            filename = os.path.basename(file_path)
            judge_name = filename.replace('judge_', '').replace('_evaluations.csv', '')
            print(f"Processing judge: {judge_name}")

            # Load evaluation results
            eval_df = pd.read_csv(file_path)

            # Filter for original perturbation
            if 'perturbation' in eval_df.columns:
                eval_df = eval_df[eval_df['perturbation'] == 'original']
            else:
                print(f"Column 'perturbation' not found in {filename}. Processing all records.")

            if eval_df.empty:
                print(f"No 'original' perturbations found for {judge_name}. Skipping.")
                continue

            # Merge with mapping
            merged_df = pd.merge(eval_df, mapping_df, on='title', how='left')

            # Calculate average score per model and length
            summary_df = merged_df.groupby(['model', 'length'])['overall_score'].mean().reset_index()

            # Ensure 'length' is a categorical type with specific order for plotting
            summary_df['length'] = pd.Categorical(summary_df['length'], categories=length_order, ordered=True)
            summary_df = summary_df.sort_values(['model', 'length'])

            # Plotting
            plt.figure(figsize=(12, 7))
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

            plt.title(f'Performance Analysis for Judge: {judge_name} (Original Summaries)', fontsize=15)
            plt.xlabel('Judged Model', fontsize=12)
            plt.ylabel('Average Overall Score', fontsize=12)
            plt.ylim(0, 5.5) # Assuming score is up to 5
            plt.legend(title='Document Length', bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()

            # Save plot
            output_filename = f'judge_{judge_name}_length_analysis.png'
            output_path = os.path.join(output_dir, output_filename)
            plt.savefig(output_path)
            plt.close()
            print(f"Saved plot to: {output_path}")

        except Exception as e:
            print(f"Error processing {file_path}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate performance plots by document length.')
    parser.add_argument('--judge', type=str, help='Specific judge name to filter (e.g. gpt-4o-mini). If omitted, all judges are processed.')
    args = parser.parse_args()

    generate_plots(args.judge)
