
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

    print("\nIMPROVED RESEARCHPILOT CHUNKING")
    print("=" * 50)

    print("Original characters:", len(text))
    print("Total chunks:", len(chunks))

    print(
        "Largest chunk:",
        max(len(chunk) for chunk in chunks)
    )

    print("\nFIRST THREE CHUNKS")

    for index, chunk in enumerate(chunks[:3], start=1):

        print(f"\nCHUNK {index}")
        print("-" * 50)
        print(chunk[:500])

    print("\nChunking completed!")


if __name__ == "__main__":
    main()
