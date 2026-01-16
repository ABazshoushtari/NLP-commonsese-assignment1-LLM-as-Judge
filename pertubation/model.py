import torch
import json
import re
from transformers import pipeline

model_id = "openai/gpt-oss-20b"

# Initialize the pipeline
pipe = pipeline(
    "text-generation",
    model=model_id,
    dtype=torch.bfloat16, # Use dtype directly to avoid warning
    device_map="auto",
)

sentence = "Unlike the dense proprietary models, gpt-oss-20b uses a highly optimized Mixture-of-Experts design to run efficiently on consumer hardware (like laptops with 16GB+ RAM)."

messages = [
    {
        "role": "system",
        "content": "You are a helpful assistant that paraphrases sentences. You must always respond in valid JSON format with a single key 'paraphrase'."
    },
    {
        "role": "user",
        "content": f"Paraphrase the following sentence. Output your answer as JSON like this: {{\"paraphrase\": \"your paraphrased sentence here\"}}\n\nSentence: {sentence}"
    },
]

# Generate output
outputs = pipe(
    messages,
    max_new_tokens=256,
    do_sample=False,
)

# Extract the content from the last message
full_content = outputs[0]["generated_text"][-1]['content']

# The model often includes internal reasoning before a final marker.
# We first try to find the content after "assistantfinal".
clean_content = full_content
if "assistantfinal" in full_content:
    clean_content = full_content.split("assistantfinal")[-1].strip()

# Use regex to find the JSON block in case there's still surrounding text/markdown
json_match = re.search(r'\{.*\}', clean_content, re.DOTALL)
if json_match:
    try:
        data = json.loads(json_match.group(0))
        final_output = data.get("paraphrase", "Error: Key 'paraphrase' not found in JSON")
    except json.JSONDecodeError:
        final_output = f"Error: Failed to decode JSON from: {json_match.group(0)}"
else:
    final_output = f"Error: No JSON found in output: {clean_content}"

print(f"Full Model Content: {full_content}") # Kept for debugging
print("-" * 20)
print(f"Extracted Paraphrase: {final_output}")
