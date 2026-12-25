# Census RAG Assistant

Answers questions about PDF reports with a language model that runs on your own computer, using retrieval-augmented generation (RAG). It is built with LangChain, FAISS and Ollama, and needs no paid API or API key. The pipeline is explained step by step in [rag-application-local.ipynb](rag-application-local.ipynb), and [4-rag-chat.py](4-rag-chat.py) turns it into a chat page that shows its sources.

## Problem

A small local model does not know what is inside your documents. RAG solves this by finding the most relevant passages first, then giving them to the model together with the question.

The repo builds up to that in four steps:

| Step | File | What it does |
|---|---|---|
| 1 | `1-simple-inference.py` | Sends one prompt to the local model and prints the reply |
| 2 | `2-gradio-chat.py` | A chat page in the browser that keeps the conversation history |
| 3 | `rag-application-local.ipynb` | Builds the RAG pipeline and compares answers with and without the PDFs |
| 4 | `4-rag-chat.py` | A chat page that answers from the PDFs and lists the files and pages it searched |

## Documents

Four U.S. Census Bureau reports, 63 pages in total, included in `us_census/`:

| File | Report | Pages |
|---|---|---|
| `acsbr-015.pdf` | Health Insurance Coverage Status and Type by Geography: 2021 and 2022 | 18 |
| `acsbr-016.pdf` | Poverty in States and Metropolitan Areas: 2022 | 15 |
| `acsbr-017.pdf` | Household Income in States and Metropolitan Areas: 2022 | 9 |
| `p70-178.pdf` | Occupation, Earnings, and Job Characteristics | 21 |

## Approach

1. **Load:** read every PDF in `us_census/`, one document per page.
2. **Split:** cut the pages into chunks of up to 700 characters with a 50-character overlap, which gives 398 chunks.
3. **Embed:** turn each chunk into a vector with `sentence-transformers/all-MiniLM-L6-v2`, on the CPU.
4. **Store:** index the vectors with FAISS, in memory.
5. **Retrieve:** find the 3 chunks most similar to the question.
6. **Answer:** pass those chunks and the question to `phi` through Ollama. The prompt asks for at most five sentences, and for the model to say so when it can't find the answer.

## Example

The notebook asks the same question with and without RAG:

> What are the trends in median household income across different states in the United States between 2021 and 2022?

| | Answer from `phi` |
|---|---|
| Without RAG | Says it cannot provide the data and suggests looking on government websites |
| **With RAG** | Median household income was $74,755 in 2022, down 0.8%. It rose in 5 states, fell in 17, and did not change significantly in 28 states, the District of Columbia and Puerto Rico |

All three retrieved chunks came from the household income report (`acsbr-017.pdf`), and the figures match its text. This is one example, not a measured accuracy.

## How to run

Requires Python 3.12 or newer and [Ollama](https://ollama.com/download).

```bash
git clone https://github.com/hassan-dev241/census-rag-assistant.git
cd census-rag-assistant

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
ollama pull phi
```

Make sure Ollama is running, then start any of the four steps:

```bash
python 1-simple-inference.py
python 2-gradio-chat.py                        # then open the local address it prints
jupyter notebook rag-application-local.ipynb   # then choose Run > Run All Cells
python 4-rag-chat.py                           # then open the local address it prints
```

Steps 3 and 4 need internet access the first time, to download the embedding model. After that, everything runs offline. Answers can be slow without a GPU.

To use your own documents, replace the PDFs in `us_census/` and restart `4-rag-chat.py`.

## Known limitations

- The FAISS index is not saved, so it is rebuilt every time the notebook or `4-rag-chat.py` starts.
- `4-rag-chat.py` answers each question on its own, so follow-up questions need to be complete.
- Text extracted from tables and charts can be messy, so questions about exact table values may get poor answers.
- `phi` is a small model and can make mistakes. Check important answers against the listed pages.

## Files

| File | Description |
|---|---|
| `1-simple-inference.py` | One prompt to the local model |
| `2-gradio-chat.py` | Chat page without documents |
| `rag-application-local.ipynb` | The RAG pipeline, step by step |
| `4-rag-chat.py` | Chat page that answers from the PDFs |
| `us_census/` | The four PDF reports |
| `requirements.txt` | Python dependencies |
