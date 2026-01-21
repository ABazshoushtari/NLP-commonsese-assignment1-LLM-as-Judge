"""
Simple script to test LLM calls and JSON extraction for first row
"""
import pandas as pd
import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pipelines import PerturbationPipelines

# Load the CSV to get the first row
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, "../../"))
input_csv = os.path.join(project_root, "NLP_commonsese_assignment1/30_docs_wiki_with_gpt4o_mini_summary_role1_updated.csv")

print("Loading CSV...")
df = pd.read_csv(input_csv)

# Get first row summary
first_summary = df.iloc[0]["gpt-4o-mini_summary"]

print("="*80)
print("TESTING PERTURBATIONS ON FIRST ROW")
print("="*80)
print(f"\nOriginal summary:\n{first_summary}\n")

# Initialize pipelines
model_id = "openai/gpt-oss-20b"
print(f"Initializing model: {model_id}")
pipelines = PerturbationPipelines(model_id=model_id, max_new_tokens=4096)

print("\n" + "="*80)
print("TESTING PERTURBATIONS")
print("="*80)

# Test each perturbation individually
print("\n1. BACK TRANSLATION")
print("-"*80)
try:
    result = pipelines.back_translate(first_summary)
    print(f"Result: {result}\n")
except Exception as e:
    print(f"ERROR: {e}\n")
    import traceback
    traceback.print_exc()

print("\n2. PARAPHRASING")
print("-"*80)
try:
    result = pipelines.paraphrase(first_summary)
    print(f"Result: {result}\n")
except Exception as e:
    print(f"ERROR: {e}\n")
    import traceback
    traceback.print_exc()

print("\n3. BULLET POINTS")
print("-"*80)
try:
    result = pipelines.to_bullet_points(first_summary)
    print(f"Result: {result}\n")
except Exception as e:
    print(f"ERROR: {e}\n")
    import traceback
    traceback.print_exc()

print("\n4. LENGTHENING")
print("-"*80)
try:
    result = pipelines.lengthen(first_summary)
    print(f"Result: {result}\n")
except Exception as e:
    print(f"ERROR: {e}\n")
    import traceback
    traceback.print_exc()

print("\n" + "="*80)
print("TEST COMPLETE")
print("="*80)
