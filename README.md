# ResearchPilot

**ResearchPilot is a local, AI-powered research paper assistant.** It lets a user select an indexed academic paper, ask a question, receive an answer grounded in retrieved passages, inspect the cited evidence and page references, review experimental claim-verification results, and export a Markdown report.

The project uses a Retrieval-Augmented Generation (RAG) pipeline. It does not train a new language model.

## Features

- Read academic PDFs and extract text page by page with PyMuPDF.
- Split extracted text into overlapping chunks while retaining page metadata.
- Create semantic embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
- Store and retrieve paper passages using a persistent ChromaDB collection.
- Generate answers locally through Ollama using the `qwen3:4b` model.
- Attach source references to answer statements and display retrieved evidence.
- Run experimental claim-level checks with `supported`, `partially_supported`, and `unsupported` statuses.
- Export the answer, retrieved sources, and verification summary as a Markdown report.
- Search arXiv and download paper PDFs through the ingestion modules.

## Architecture

```mermaid
flowchart TD
    A[Research paper PDF] --> B[PyMuPDF page extraction]
    B --> C[Text chunking with page metadata]
    C --> D[Sentence Transformers embeddings]
    D --> E[(ChromaDB vector store)]
    F[User question] --> G[Question embedding]
    G --> H[Semantic retrieval]
    E --> H
    H --> I[Retrieved passages and source IDs]
    I --> J[Ollama / Qwen3 answer generation]
    J --> K[Claim-level citation verification]
    K --> L[Streamlit research workspace]
    L --> M[Markdown report export]
```

## Technology stack

| Area | Technology |
|---|---|
| Language | Python 3.12 |
| User interface | Streamlit |
| Local language model | Ollama + Qwen3 4B (`qwen3:4b`) |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector database | ChromaDB |
| PDF extraction | PyMuPDF |
| arXiv access / downloads | HTTPX and the arXiv API |

## Repository structure

```text
ResearchPilot_v1/
├── data/
│   ├── chroma_db/                 # Included demo vector index
│   ├── papers.json                # Metadata for the two indexed demo papers
│   ├── verification_eval.json     # Small, manually curated verifier test set
│   └── verification_eval_results.json
├── src/
│   ├── agents/
│   │   └── paper_analyzer.py
│   ├── ingestion/
│   │   ├── arxiv_client.py
│   │   ├── pdf_downloader.py
│   │   └── pdf_reader.py
│   ├── llm/
│   │   └── llm_client.py
│   ├── rag/
│   │   ├── citation_verifier.py
│   │   ├── embedding_model.py
│   │   ├── rag_pipeline.py
│   │   ├── text_chunker.py
│   │   └── vector_store.py
│   ├── app.py
│   ├── main.py
│   └── test_*.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Requirements

- Windows, macOS, or Linux.
- Python 3.12 recommended (the project was developed and tested in a Python 3.12 environment).
- [Ollama](https://ollama.com/) installed and running.
- The `qwen3:4b` model available in Ollama.
- Internet access on first use to download Python packages and the embedding model. Internet is also needed for arXiv search and PDF downloads.

## Setup on Windows

Open Command Prompt in the project folder and run:

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install the local language model:

```cmd
ollama pull qwen3:4b
```

Make sure Ollama is running. If the Ollama desktop application is not already running its local service, open a separate terminal and run:

```cmd
ollama serve
```

The first application run may download `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face. The embedding model is configured to run on CPU.

## Run the application

From the repository root (the folder containing `src` and `data`), run:

```cmd
python -m streamlit run src/app.py
```

Open the local URL printed by Streamlit, usually:

```text
http://localhost:8501
```

Select one of the indexed papers, enter a question, and click **Research**. Review the generated answer, expand the evidence and claim-verification sections, and use **Download Research Report** to export a Markdown file.

Stop the local server with `Ctrl+C` in the terminal where Streamlit is running.

## Included demo papers

The included ChromaDB index contains passages for these two demo papers:

1. [Changing Data Sources in the Age of Machine Learning for Official Statistics](https://arxiv.org/abs/2306.04338v1)
2. [DOME: Recommendations for supervised machine learning validation in biology](https://arxiv.org/abs/2006.16189v4)

The PDFs themselves are not included in this repository package. The prebuilt vector index is included so the demo can retrieve the already-indexed passages without first rebuilding the database. If you rebuild the index, obtain the PDFs from their arXiv pages and place them in `data/pdfs/` using the arXiv IDs as filenames.

## Useful test commands

Run these from the repository root with the Python virtual environment activated.

Basic chunking tests:

```cmd
python -m src.test_chunker
python -m src.test_chunker_quality
```

End-to-end RAG test for the DOME paper (requires Ollama and the local model):

```cmd
python -m src.test_rag_second_paper
```

Claim-verifier evaluation on the small curated dataset (requires Ollama and the local model):

```cmd
python -m src.test_verifier_eval
```

The verifier dataset contains only a small number of manually written examples. Its results are useful as a development check, not as a general benchmark of citation accuracy.

## Current limitations

- Claim verification is experimental and uses an LLM to judge whether cited passages support extracted claims. It can make mistakes.
- Some answers may contain claims with missing, partially supported, or unsupported citations. Always inspect the source passages and original paper before relying on an answer.
- `complete: true` in the verification summary means the extracted claims were checked; it does not mean every claim was supported. Check the individual statuses and the `verified` field as well.
- The app currently works with papers already represented in the ChromaDB index. Discovering a paper through arXiv does not automatically make it searchable; its PDF must also be extracted, chunked, embedded, and indexed.
- The included demo index contains two papers. Add and index more papers before using them in the workspace.
- This is a local portfolio prototype, not a production-grade academic fact-checking system.

## Privacy and execution

Language-model inference is performed locally through Ollama. The embedding model runs locally after it has been downloaded. Initial package/model downloads and arXiv search or PDF retrieval require an internet connection.

## Resume-ready project summary

**ResearchPilot — Local LLM-powered Research Paper Assistant**

Built a Python research assistant using Streamlit, Ollama/Qwen3, Sentence Transformers, and ChromaDB. Implemented PDF text extraction, page-aware chunking, semantic retrieval, evidence-grounded answer generation, claim-level citation checks, and Markdown report export.
