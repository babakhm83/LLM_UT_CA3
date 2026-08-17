# LLM Coursework: LLM-as-a-Judge and Retrieval-Augmented Generation

Coursework for a graduate Large Language Models course, covering two connected areas: using an LLM to score and compare responses ("LLM-as-a-judge"), and building and evaluating Retrieval-Augmented Generation pipelines with sparse, dense, and multi-query retrieval strategies.

**Course:** Large Language Models, Spring 2025
**Author:** Babak Hosseini Mohtasham

---

## Overview

The assignment is built around two practical LLM-engineering skills: first, using a small open model as an automated judge — scoring responses against a rubric, and choosing between two candidate responses — and understanding where that judge agrees or disagrees with human evaluators; second, building a working RAG pipeline end to end, comparing retrieval strategies, and evaluating pipeline quality both manually and with an automated framework.

**Part 1 — LLM-as-a-Judge** (`LLM_HW3_Part1_LLM_as_a_Judge.ipynb`)

1. Explore and statistically analyze the Feedback-Bench dataset (5,000 instruction/response pairs, each with a 1–5 human quality score against six rubric criteria), including checking for biases such as response-length correlation with score.
2. Load `microsoft/Phi-3-mini-4k-instruct` and construct prompts that ask it to reproduce the human rubric score for a given instruction/response pair.
3. Parse the model's output into a numeric score and evaluate agreement with human scores using rank correlation (Spearman, Kendall), MAE, RMSE, and exact-match accuracy, then discuss which metric is most appropriate for this kind of ordinal scoring task.
4. Explore alternative judgment strategies (e.g., different scoring scales, prompt variants) and analyze how they affect agreement with human judgments.
5. Use two smaller LLMs (`Qwen1.5-1.8B-Chat` and `StableLM-2-Zephyr-1.6B`) as pairwise preference judges on the Human-Like DPO dataset — given a prompt and two candidate responses (chosen/rejected), have each model pick the better one — and compare judge accuracy against the dataset's ground-truth preference labels across two prompt template variants.

**Part 2 — Retrieval-Augmented Generation** (`LLM_HW3_Part2_RAG.ipynb`)

6. Build foundational LangChain components: a text-generation pipeline around `microsoft/Phi-4-mini-instruct`, a simple conversational chain, and a structured-output (JSON) extraction chain, including a discussion of how sampling parameters (temperature, top-p, top-k) affect generation quality and format adherence.
7. Build a RAG pipeline over a subset of the RecipeNLG recipe dataset, comparing a sparse TF-IDF retriever against a dense semantic retriever (`BAAI/bge-small-en` embeddings with a FAISS vector store).
8. Design a small evaluation query set and manually compare answer quality across the LLM-only, sparse-RAG, and semantic-RAG configurations, then automate this evaluation using the `ragas` framework and compare its results to the manual evaluation.
9. Implement `MultiQueryRetriever` (LLM-generated query paraphrases fused into a single retrieval step) as an additional retrieval strategy, and evaluate whether it improves answer quality over the single-query semantic retriever.
10. Answer conceptual questions on Cache-Augmented Generation and multi-modal (CLIP-based) RAG as points of comparison to the pipelines built in this assignment.

## Repository Structure

| File | Description |
|---|---|
| [`LLM_HW3_Part1_LLM_as_a_Judge.ipynb`](./LLM_HW3_Part1_LLM_as_a_Judge.ipynb) | Dataset analysis, Phi-3-mini scoring evaluation against Feedback-Bench, alternative judgment strategies, and the DPO pairwise-preference judge comparison. All cells were executed and outputs preserved. |
| [`LLM_HW3_Part2_RAG.ipynb`](./LLM_HW3_Part2_RAG.ipynb) | LangChain fundamentals, the sparse/semantic/multi-query RAG pipelines over RecipeNLG, and both manual and `ragas`-based evaluation. All cells were executed and outputs preserved. |
| [`data_5000.csv`](./data_5000.csv) | The Feedback-Bench dataset subset used in Part 1 |

## Key Results

**Phi-3-mini's default-prompt rubric scoring reached a Spearman correlation of 0.744 with human scores** (Kendall's tau 0.650, exact-match accuracy 42%, MAE 0.68), the strongest of the judgment strategies tested — alternative scoring-scale variants explored in section 1.5 reduced agreement by roughly 10 correlation points, which the notebook attributes to the prompt's rubric descriptions being written specifically around the original 1–5 scale.

**Judgment strategy comparison (Spearman correlation with human scores, Feedback-Bench):**

| Strategy | Spearman ρ | Accuracy |
|---|---|---|
| **Default prompt (1–5 scale)** | **0.744** | 42% |
| Alternative scale variant 1 | 0.732 | 32% |
| Alternative scale variant 2 | 0.662 | 36% |

**As a pairwise preference judge on the Human-Like DPO dataset, prompt design mattered substantially.** Comparing two prompt templates for asking a judge model to pick the better of a chosen/rejected response pair, the more effective template reached 66.0% agreement with the dataset's ground-truth preference labels, versus 58.2% for the simpler template — an 8-point gap attributable purely to how the comparison was framed in the prompt, with the same underlying judge model.

**RAG pipeline comparison.** Manual evaluation across a 5-query test set found that the sparse (TF-IDF) and semantic (BGE embeddings) retrievers each helped on different query types — semantic retrieval handled paraphrased or non-literal queries better, while sparse retrieval occasionally located the same information faster when queries closely matched recipe terminology — and automated `ragas` evaluation broadly corroborated the manual assessment while surfacing some cases where the two evaluation methods disagreed, discussed directly in the notebook's report sections. `MultiQueryRetriever` performed comparably to the single-query semantic retriever on this dataset, correctly resolving at least one query the baseline retriever missed, without a clear overall improvement across the full query set.

## Reproducing the Results

Both notebooks were developed for Google Colab.

**Part 1:**
1. Open [`LLM_HW3_Part1_LLM_as_a_Judge.ipynb`](./LLM_HW3_Part1_LLM_as_a_Judge.ipynb).
2. Run all cells top to bottom; `microsoft/Phi-3-mini-4k-instruct`, `Qwen/Qwen1.5-1.8B-Chat`, and `stabilityai/stablelm-2-zephyr-1_6b` are loaded directly from Hugging Face, along with `data_5000.csv` (Feedback-Bench) and the `HumanLLMs/Human-Like-DPO-Dataset`.
3. A GPU runtime is strongly recommended for running inference across all three models.

**Part 2:**
1. Open [`LLM_HW3_Part2_RAG.ipynb`](./LLM_HW3_Part2_RAG.ipynb).
2. Run all cells top to bottom; dependencies (`langchain`, `faiss-cpu`, `ragas`, `sentence-transformers`) are installed within the notebook, and `microsoft/Phi-4-mini-instruct` plus the RecipeNLG subset are fetched automatically.
3. A GPU runtime is recommended for the generation steps; retrieval-only experimentation can run on CPU.

## Notes on Scope

- This repository originates as coursework: both notebooks retain their original assignment structure, task descriptions, and point allocations, and reflect a fixed assignment specification rather than an independently scoped project.
- The notebook's own `evaluate` function in Part 1 contains a print-label bug (it prints two lines both labeled "Kendall rank correlation coefficient," when the second line is actually Spearman's ρ from `scipy.stats.spearmanr`); the Spearman figure reported above and used elsewhere is read from the correct underlying statistic, not the mislabeled print output.
- RAG evaluation in Part 2 uses a small, manually designed 5-query test set (expanded from an initial example) drawn from the first 100 recipes in the dataset, appropriate for illustrating pipeline differences at assignment scale rather than for benchmark-level conclusions.
- Both notebooks include an "AI Disclosure" section noting external AI tool usage (Grok for Part 1, ChatGPT for Part 2) as required by the assignment's academic integrity policy.
