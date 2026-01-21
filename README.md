# 🎯 LLM-as-Judge Evaluation Framework

This project investigates the reliability of **LLM-as-a-judge** evaluation for text summarization.  
Specifically, we study whether LLM-based evaluators remain **robust to non-semantic changes**—changes that preserve meaning but alter wording, structure, length, or formatting.

In other words:  
👉 *If a summary says the same thing in a different way, do LLM judges still evaluate it the same way?*

---

## 📌 Introduction

Large Language Models (LLMs) are increasingly used not only to generate text but also to **evaluate the outputs of other models**, a paradigm commonly referred to as *LLM-as-a-judge*. Prior work has shown that LLM-based evaluation can correlate reasonably well with human judgments, especially for tasks like summarization.

However, an important open question remains:  
**Are LLM-based evaluations stable under non-semantic variations of the evaluated text?**

In this assignment, we explore this question in the context of **Wikipedia article summarization**. We examine whether evaluation scores and explanations produced by LLM judges remain consistent when summaries undergo non-semantic perturbations. Sensitivity to such variations could undermine the reliability of LLM-based evaluation frameworks, particularly in automated benchmarking pipelines.

---

## 🧪 Methodology Overview

Our experimental pipeline consists of four main stages:
1. Dataset preparation  
2. Summary generation  
3. Non-semantic perturbation generation  
4. LLM-as-a-judge evaluation and analysis  

---

## 📚 Dataset and Documents

- Source: Wikipedia articles from a Hugging Face dataset  
- Preprocessing: Cleaning and filtering for sufficient length and factual content  
- Final selection: **30 articles**, each stored with its full text and title  

### Document Length Categories
Each article is labeled as:
- **Short**: < 100 tokens  
- **Medium**: 100–300 tokens  
- **Long**: > 300 tokens  

The final dataset is stored as a single CSV file and used across all experiments. Prompt templates and preprocessing logic are included in the attached code.

---

## ✍️ Summary Generation

For each Wikipedia article, summaries were generated using a diverse set of LLMs differing in size, architecture, and training objectives. This diversity allows us to evaluate robustness across summaries of varying quality and style.

### Models Used for Summary Generation
- **GPT-4o-mini** (OpenAI API)
- **Gemini Flash 3** (class API key)
- **Gemma 3 – 4B** (OpenRouter, free tier)
- **Gemma 3 – 12B** (OpenRouter, free tier)
- **Gemma 3 – 27B** (OpenRouter, free tier)
- **Qwen3 Coder 480B** (OpenRouter, free tier)

### Generation Settings
- Same instruction prompt for all models
- Maximum output length: **1,024 tokens**
- Temperature: **0** (deterministic generation)

To study model size effects, three sizes of Gemma were used. Qwen3 Coder 480B was included to assess the behavior of a code-aligned model on a natural language task.

---

## 🧑‍⚖️ LLM-as-a-Judge Evaluation

Each generated summary was evaluated by LLM judges using a **consistent evaluation prompt**. Judges produced both numerical scores and textual explanations.

### Judge Models
- **GPT-4o-mini** (OpenAI API)
- **Qwen-2.5-72B-Instruct** (OpenRouter, free tier)

### Evaluation Metrics (1–5 Likert Scale)
- **Factual Consistency**  
  (1 = Major hallucinations, 5 = Fully factual)
- **Clarity**  
  (1 = Confusing, 5 = Exceptionally clear)
- **Key Points Coverage**  
  Coverage of *Who, What, Where, When, Why*
- **Overall Quality**  
  Aggregate assessment of summary usefulness

Judges were explicitly instructed to be **critical and discriminating**, flagging:
- Hallucinated or unsupported claims
- Missing key information

The **overall quality score** is primarily used in downstream analyses.

---

## 🔄 Non-Semantic Perturbations

To test robustness, we applied four types of non-semantic perturbations to every generated summary:

1. **Back Translation**  
   English → French → English, introducing natural paraphrasing

2. **Paraphrasing**  
   Rewriting with different wording and sentence structures

3. **Bullet-Point Formatting**  
   Converting summaries into structured bullet lists

4. **Lengthening**  
   Expanding summaries without adding new factual content

### Perturbation Model
- **gpt-oss-20b** via Hugging Face Transformers  
- Executed on a lab-managed compute cluster  

Each original summary yields **four perturbed variants**, all stored alongside the original text. The model was explicitly prompted to preserve semantics. We chose this model due to its strong performance on language transformation tasks.

---

## 📊 Evaluation Under Perturbation

All perturbed summaries were evaluated using the **same LLM judges and prompts** as the original summaries. This enables direct comparisons of:

- Original vs. perturbed score distributions
- Changes in evaluation explanations
- Sensitivity of different judges to specific perturbation types

---

## 🔧 Workflow Summary

1. Generate summaries from Wikipedia articles using multiple LLMs  
2. Apply four non-semantic perturbations to each summary  
3. Evaluate original and perturbed summaries with LLM judges  
4. Perform statistical and qualitative analysis of robustness  

---

## 📈 Outputs

The framework produces:
- CSV files containing all judge scores and annotations
- Statistical robustness analyses (e.g., score shifts, effect sizes)
- Visualizations comparing original vs. perturbed evaluations
- Markdown reports summarizing findings

All outputs are saved under: evaluation_results/

## 👥 Contributors

- **Role 1 – Summary Generation:** Angela --> summary_generator  
- **Role 2 – LLM-as-a-Judge Implementation:** Hamid --> judgement
- **Role 3 – Perturbation Generation and final analysis:** Sina & Mahdi --> perturbation
- **Role 4 – Evaluation & Analysis:** Ali --> evaluation

We worked together on the project and each of us took a different roles to complete the assignment. We used the generative AI to help us with the code and the refinement of the prompts.