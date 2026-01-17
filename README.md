Role 1 (Angela):
- Please refer to `assignment1_role1_v1_updated.ipynb` & `assignment1_role1_v2_updated` for details (`assignment1_role1_v1.ipynb` is now outdated)
- First, I preprocessed the Wiki dataset and narrowed down to 30 documents (The output file is `30_docs_wiki_v2.csv`)
- System prompt for generating summary is: "You are given a Wikipedia article. Your task is to write a factual summary of the article."
- Then, I used OpenAI's `gpt-4o-mini` to generate summaries of these documents (based on `full_text`)
  - The used API Key is owned by my research lab, so please do not distribute. If you call the API key, the activity can be seen on my side - so you can use for this assignment's purpose but not for others.

- [Updated by 260116] I changed the max tokens to 1024 - this way, the generated summary is not truncated. Also, the updated .ipynb files are: `assignment1_role1_v1_updated.ipynb` (contains gpt-4o-mini) & `assignment1_role1_v2_updated` (contains qwen3) and `assignment1_role1_v3.ipynb` (contains gemini)
- Role 2 can start the task importing this csv file directly: `30_docs_wiki_with_gpt4o_mini_summary_and_qwen3_summary_and_gemini_role1.csv`
- [The most up-to-date] I completed running the gemma models (4b, 12b, 27b) to generate summaries using different API keys. Please refer to `assignment1_role1_v4.ipynb`
- Role 1 part is fully done; the most up-to-date csv file is: `30_docs_wiki_with_all_models_role1.csv`. Please use this file to continue tasks for Role 2 and so on. 
