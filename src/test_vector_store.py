
from csv import reader
import json
from pathlib import Path

from src.ingestion.pdf_reader import PDFReader
from src.rag.text_chunker import TextChunker
from src.rag.embedding_model import EmbeddingModel
from src.rag.vector_store import VectorStore


def main():

    # 1. Load paper metadata
    with open("data/papers.json", "r", encoding="utf-8") as file:
        papers = json.load(file)

    if not papers:
        print("No papers available.")
        return

    paper = papers[0]

    paper_id = paper["url"].rstrip("/").rsplit("/", 1)[-1]

    pdf_path = Path("data/pdfs") / f"{paper_id}.pdf"

    if not pdf_path.exists():
        print("PDF not found:", pdf_path)
        return

    # 2. Extract PDF text
    reader = PDFReader()

    pages = reader.extract_pages(str(pdf_path))

    chunker = TextChunker(
        chunk_size=1000,
        overlap=200
    )

    chunks = []
    chunk_pages = []

    for page in pages:

        page_chunks = chunker.split_text(page["text"])

        chunks.extend(page_chunks)

        chunk_pages.extend(
            [page["page_number"]] * len(page_chunks)
    )

    print("Pages extracted:", len(pages))
    print("Total chunks:", len(chunks))
    print("Page mappings:", len(chunk_pages))
    print("First 10 page mappings:", chunk_pages[:10])

   

    # 4. Generate embeddings
    print("Generating embeddings...")

    embedding_model = EmbeddingModel()
    embeddings = embedding_model.generate_embeddings(chunks)

    # 5. Store everything in ChromaDB
    print("\nCreating vector database...")

    vector_store = VectorStore()

    stored_count = vector_store.index_chunks(
        chunks=chunks,
        embeddings=embeddings,
        paper=paper,
        chunk_pages=chunk_pages
    )
    stored = vector_store.collection.get(
        ids=[f"{paper_id}_chunk_0"],
        include=["metadatas"]
    )

    print("\nFIRST STORED METADATA:")
    print(stored["metadatas"][0])

    print("Chunks stored:", stored_count)
    print("Total records in database:", vector_store.collection.count())

    # 6. Search using a natural-language question
    question = (
        "What are the main risks associated with changing "
        "data sources in machine learning for official statistics?"
    )

    print("\nSearching for:", question)

    query_embedding = embedding_model.generate_embeddings(
        [question]
    )[0]

    results = vector_store.search(
        query_embedding=query_embedding,
        n_results=3,
        paper_id=paper_id
    )

    # 7. Display search results
    print("\nRESEARCHPILOT SEMANTIC SEARCH")
    print("=" * 60)

    for rank, result in enumerate(results, start=1):

        print(f"\nRESULT {rank}")
        print("-" * 60)

        print("Paper:", result["metadata"]["title"])
        print("Chunk:", result["metadata"]["chunk_index"])
        print("Distance:", round(result["distance"], 4))
        print("\nRelevant text:")
        print(result["text"][:500])

    print("\nVector database test completed!")


if __name__ == "__main__":
    main()
