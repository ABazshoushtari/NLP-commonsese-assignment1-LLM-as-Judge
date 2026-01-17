import torch
import pandas as pd
import os
import sys
from tqdm import tqdm

# Add the current directory to sys.path so we can import PerturbationPipelines
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from pipelines import PerturbationPipelines

def main():
    # Define paths dynamically relative to this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, "../../"))
    
    input_csv = os.path.join(project_root, "NLP_commonsese_assignment1/30_docs_wiki_with_gpt4o_mini_summary_role1_updated.csv")
    output_csv = os.path.join(project_root, "NLP_commonsese_assignment1/30_docs_wiki_with_perturbations.csv")

    # Load the data
    print(f"Loading data from {input_csv}...")
    if not os.path.exists(input_csv):
        print(f"Error: Input file not found at {input_csv}")
        return

    df = pd.read_csv(input_csv)
    
    # Check if the required column exists
    if 'gpt-4o-mini_summary' not in df.columns:
        print(f"Error: Column 'gpt-4o-mini_summary' not found in CSV. Available columns: {df.columns.tolist()}")
        return

    # Initialize the perturbation pipelines
    model_id = "openai/gpt-oss-20b"
    print(f"Initializing PerturbationPipelines with model {model_id}...")
    pipelines = PerturbationPipelines(model_id=model_id, max_new_tokens=256)

    # Dictionary to store results for new columns
    perturbation_results = {
        'back_translated_summary': [],
        'paraphrased_summary': [],
        'bullet_points_summary': [],
        'lengthened_summary': []
    }

    # Process each summary
    # NOTE: To process only a few rows for testing, you can uncomment the line below:
    # df = df.head(3) 
    
    total_rows = len(df)
    print(f"Starting perturbations for {total_rows} rows...")

    for i, row in tqdm(df.iterrows(), total=total_rows, desc="Processing Summaries"):
        summary = row['gpt-4o-mini_summary']
        
        # Skip empty summaries
        if pd.isna(summary) or str(summary).strip() == "":
            for key in perturbation_results:
                perturbation_results[key].append(None)
            continue
            
        try:
            # Apply all perturbations from pipelines.py
            results = pipelines.apply_all_perturbations(str(summary))
            
            perturbation_results['back_translated_summary'].append(results['back_translated'])
            perturbation_results['paraphrased_summary'].append(results['paraphrased'])
            perturbation_results['bullet_points_summary'].append(results['bullet_points'])
            perturbation_results['lengthened_summary'].append(results['lengthened'])
            
        except Exception as e:
            print(f"Error processing row {i+1}: {e}")
            for key in perturbation_results:
                perturbation_results[key].append(f"Error: {str(e)}")

    # Add new columns to the dataframe
    for column_name, data_list in perturbation_results.items():
        df[column_name] = data_list

    # Save the updated dataframe to a new CSV
    print(f"\nSaving results to {output_csv}...")
    df.to_csv(output_csv, index=False)
    print("Process completed successfully!")

if __name__ == "__main__":
    main()
