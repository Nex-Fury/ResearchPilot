
from src.rag.embedding_model import EmbeddingModel
from src.rag.text_chunker import TextChunker
from src.ingestion.pdf_reader import PDFReader


def main():

    reader = PDFReader()

    text = reader.extract_text(
        "data/pdfs/2306.04338v1.pdf"
    )

    chunker = TextChunker(
        chunk_size=1000,
        overlap=200
    )

    chunks = chunker.split_text(text)

    print("Loading embedding model...")

    embedding_model = EmbeddingModel()

    embeddings = embedding_model.generate_embeddings(chunks)

    print("\nRESEARCHPILOT EMBEDDING RESULTS")
    print("=" * 50)

    print("Total chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)
    print("Dimensions per chunk:", embeddings.shape[1])

    assert embeddings.shape == (len(chunks), 384)

    print("\nEmbedding generation successful!")


if __name__ == "__main__":
    main()
