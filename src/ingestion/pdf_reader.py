
import pymupdf


class PDFReader:

    def extract_pages(self, pdf_path: str):

        pages = []

        try:
            with pymupdf.open(pdf_path) as document:

                for page_number, page in enumerate(
                    document, start=1
                ):

                    text = page.get_text("text").strip()

                    if text:
                        pages.append({
                            "page_number": page_number,
                            "text": text
                        })

            return pages

        except Exception as error:
            print(f"PDF extraction error: {error}")
            return []

    def extract_text(self, pdf_path: str) -> str:

        pages = self.extract_pages(pdf_path)

        return "\n\n".join(
            f"--- Page {page['page_number']} ---\n{page['text']}"
            for page in pages
        )
