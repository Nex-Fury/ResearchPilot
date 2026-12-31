
import json
from pathlib import Path

from src.ingestion.pdf_downloader import PDFDownloader
from src.ingestion.pdf_reader import PDFReader
from src.rag.text_chunker import TextChunker
from src.rag.embedding_model import EmbeddingModel
from src.rag.vector_store import VectorStore


def main():

    # Load previously discovered papers
    with open("data/papers.json", "r", encoding="utf-8") as file:
        papers = json.load(file)

    if len(papers) < 2:
        print("A second research paper is not available.")
        return

    # Select the second paper
    paper = papers[1]

    paper_id = paper["url"].rstrip("/").rsplit("/", 1)[-1]

    print("\nSECOND PAPER INGESTION")
    print("=" * 60)
    print("Title:", paper["title"])
    print("Paper ID:", paper_id)

    # Download PDF if it doesn't already exist
    pdf_path = Path("data/pdfs") / f"{paper_id}.pdf"

    if not pdf_path.exists():

        downloader = PDFDownloader()
        pdf_path = Path(
            downloader.download(paper["url"])
        )

    print("\nPDF available:", pdf_path)

    # Extract individual pages
    reader = PDFReader()
    pages = reader.extract_pages(str(pdf_path))

    if not pages:
        print("No PDF text could be extracted.")
        return

    # Chunk each page separately to preserve page numbers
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

    if not chunks:
        print("No text chunks were generated.")
        return

    print("Pages extracted:", len(pages))
    print("Chunks generated:", len(chunks))

    # Generate embeddings
    print("\nGenerating embeddings...")

    embedding_model = EmbeddingModel()
    embeddings = embedding_model.generate_embeddings(chunks)

    # Store in the existing ChromaDB collection
    vector_store = VectorStore()

    stored_count = vector_store.index_chunks(
        chunks=chunks,
        embeddings=embeddings,
        paper=paper,
        chunk_pages=chunk_pages
    )

    print("\nSECOND PAPER INDEXING RESULTS")
    print("=" * 60)
    print("Paper:", paper["title"])
    print("Chunks stored:", stored_count)
    print("Total database records:",
          vector_store.collection.count())

    print("\nSecond paper indexed successfully!")


if __name__ == "__main__":
    main()
