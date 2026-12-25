"""Step 4: ask questions about the PDFs in the browser, with sources."""

from pathlib import Path

import gradio as gr
import openai
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

MODEL = "phi:latest"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
PDF_FOLDER = Path(__file__).parent / "us_census"
CHUNKS_PER_QUESTION = 3

PROMPT = """Use only the context below to answer the question.
If the answer is not in the context, say "I can't find the answer in these documents."
Answer in five sentences or fewer.

Context:
{context}

Question: {question}

Answer:"""

client = openai.OpenAI(base_url="http://localhost:11434/v1", api_key="nokeyneeded")


def build_index():
    """Load the PDFs, split them into chunks and index the chunks for search."""
    pages = PyPDFDirectoryLoader(str(PDF_FOLDER)).load()
    if not pages:
        raise SystemExit(f"No PDF files found in {PDF_FOLDER}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=50)
    chunks = splitter.split_documents(pages)
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    print(f"Indexing {len(chunks)} chunks from {len(pages)} pages ...")
    return FAISS.from_documents(chunks, embeddings)


def format_sources(chunks):
    """List each file and page once, in order of relevance."""
    sources = []
    for chunk in chunks:
        source = f"- {Path(chunk.metadata['source']).name}, page {chunk.metadata['page'] + 1}"
        if source not in sources:
            sources.append(source)
    return "\n\n**Sources searched**\n" + "\n".join(sources)


def answer_question(index, question):
    """Find the most relevant chunks, then stream an answer based on them."""
    if not question.strip():
        yield "Please type a question."
        return

    chunks = index.similarity_search(question, k=CHUNKS_PER_QUESTION)
    context = "\n\n".join(chunk.page_content for chunk in chunks)
    prompt = PROMPT.format(context=context, question=question)

    answer = ""
    try:
        stream = client.chat.completions.create(
            model=MODEL,
            temperature=0.1,
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )
        for part in stream:
            if part.choices:
                answer += part.choices[0].delta.content or ""
                yield answer
    except openai.APIConnectionError:
        raise gr.Error("Can't reach Ollama. Start it and try again.")
    except openai.NotFoundError:
        raise gr.Error("The model is missing. Run: ollama pull phi")

    yield answer + format_sources(chunks)


def build_app(index):
    def respond(message, history):
        yield from answer_question(index, message)

    return gr.ChatInterface(
        fn=respond,
        title="Census RAG Assistant",
        description="Ask about the U.S. Census reports. Each question is answered on its own, "
        "without using earlier messages.",
        examples=[
            "How did median household income change between 2021 and 2022?",
            "How did the uninsured rate change across states?",
            "What was the poverty rate in 2022?",
        ],
        cache_examples=False,
    )


if __name__ == "__main__":
    build_app(build_index()).launch()
