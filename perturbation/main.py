import torch
import pandas as pd
import os
import sys
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from pipelines import PerturbationPipelines

def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target_column",
        type=str,
        required=True,
    )
    args = parser.parse_args()
    target_column = args.target_column

    model_id = "openai/gpt-oss-20b"
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, "../../"))
    
    input_csv = os.path.join(project_root, "NLP_commonsese_assignment1/data/30_docs_wiki_with_all_models_role1.csv")
    output_csv = os.path.join(project_root, f"NLP_commonsese_assignment1/data/perturbations/{target_column}_perturbations.csv")

    print(f"Loading data from {input_csv}...")
    if not os.path.exists(input_csv):
        print(f"Error: Input file not found at {input_csv}")
        return

    df = pd.read_csv(input_csv)
    
    if target_column not in df.columns:
        print(f"Error: Column '{target_column}' not found in CSV. Available columns: {df.columns.tolist()}")
        return

    pipelines = PerturbationPipelines(model_id=model_id, max_new_tokens=4096)

    perturbation_keys = ['back_translated', 'paraphrased', 'bullet_points', 'lengthened']
    perturbation_results = {
        f"{target_column}_{key}": [] for key in perturbation_keys
    }

    total_rows = len(df)
    print(f"Starting perturbations for {total_rows} rows from column '{target_column}'...")

    for i, row in tqdm(df.iterrows(), total=total_rows, desc="Processing Summaries"):
        summary = row[target_column]
        
        if pd.isna(summary) or str(summary).strip() == "":
            for key in perturbation_results:
                perturbation_results[key].append(None)
            continue
            
        try:
            results = pipelines.apply_all_perturbations(str(summary))
            
            perturbation_results[f"{target_column}_back_translated"].append(results['back_translated'])
            perturbation_results[f"{target_column}_paraphrased"].append(results['paraphrased'])
            perturbation_results[f"{target_column}_bullet_points"].append(results['bullet_points'])
            perturbation_results[f"{target_column}_lengthened"].append(results['lengthened'])
            
        except Exception as e:
            print(f"\nException processing row {i+1}: {e}")
            import traceback
            traceback.print_exc()
            for key in perturbation_results:
                perturbation_results[key].append(f"Error: {str(e)}")


    for column_name, data_list in perturbation_results.items():
        df[column_name] = data_list

    print(f"\nSaving results to {output_csv}...")
    df.to_csv(output_csv, index=False)
    print("Process completed successfully!")

if __name__ == "__main__":
    main()
