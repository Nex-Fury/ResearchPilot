
import json

from src.ingestion.pdf_downloader import PDFDownloader
from src.ingestion.pdf_reader import PDFReader


def main():

    with open("data/papers.json", "r", encoding="utf-8") as file:
        papers = json.load(file)

    if not papers:
        print("No papers available.")
        return

    paper = papers[0]

    print("Downloading:", paper["title"])

    downloader = PDFDownloader()
    pdf_path = downloader.download(paper["url"])

    print("\nPDF saved:", pdf_path)

    reader = PDFReader()
    extracted_text = reader.extract_text(pdf_path)

    print("\nPDF TEXT EXTRACTION SUCCESSFUL")
    print("=" * 60)
    print(extracted_text[:3000])

    print("\nTotal extracted characters:", len(extracted_text))


if __name__ == "__main__":
    main()
