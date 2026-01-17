Role 1 (Angela):
- Please refer to `assignment1_role1_v1_updated.ipynb` & `assignment1_role1_v2_updated` for details (`assignment1_role1_v1.ipynb` is now outdated)
- First, I preprocessed the Wiki dataset and narrowed down to 30 documents (The output file is `30_docs_wiki_v2.csv`)
- System prompt for generating summary is: "You are given a Wikipedia article. Your task is to write a factual summary of the article."
- Then, I used OpenAI's `gpt-4o-mini` to generate summaries of these documents (based on `full_text`)
  - The used API Key is owned by my research lab, so please do not distribute. If you call the API key, the activity can be seen on my side - so you can use for this assignment's purpose but not for others.
- I stopped here for now because it says Gemini API key provided by prof is expired; also, when I tried the free versions of openrouter, it would skip responding because of limited capacities (please refer to `assignment1_role1_v2.ipynb` file which shows attempts on my side)
- You can still continue with other roles using the existing file. But please feel free to provide feedback so I can solve these issues. 

- [Updated by 260116] I changed the max tokens to 1024 - this way, the generated summary is not truncated. The updated .ipynb files are: `assignment1_role1_v1_updated.ipynb` (contains gpt-4o-mini) & `assignment1_role1_v2_updated` (contains qwen3) and the output `30_docs_wiki_with_gpt4o_mini_summary_and_qwen3_summary_role1.csv`
- Role 2 can start the task importing this csv file directly: `30_docs_wiki_with_gpt4o_mini_summary_and_qwen3_summary_role1.csv`
