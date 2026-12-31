
from src.rag.text_chunker import TextChunker


def main():

    chunker = TextChunker(
        chunk_size=1000,
        overlap=200
    )

    # Test 1: Empty text
    assert chunker.split_text("") == []
    print("PASS: Empty text")

    # Test 2: Short text
    result = chunker.split_text("Machine learning is useful.")
    assert len(result) == 1
    print("PASS: Short text")

    # Test 3: Large text
    text = ("Machine learning improves predictions. " * 100)
    chunks = chunker.split_text(text)

    assert len(chunks) > 1
    assert all(len(chunk) <= 1000 for chunk in chunks)
    print("PASS: Large text and maximum chunk size")

    # Test 4: Invalid configuration
    try:
        TextChunker(chunk_size=100, overlap=100)
        raise AssertionError("Invalid configuration accepted")
    except ValueError:
        print("PASS: Invalid configuration rejected")

    print("\nAll chunker quality tests passed!")


if __name__ == "__main__":
    main()
