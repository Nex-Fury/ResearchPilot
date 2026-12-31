
import httpx
from pathlib import Path
from urllib.parse import urlparse


class PDFDownloader:

    def download(self, paper_url: str, output_dir="data/pdfs"):

        paper_id = urlparse(paper_url).path.split("/")[-1]

        if not paper_id:
            raise ValueError("Invalid arXiv paper URL")

        pdf_url = f"https://arxiv.org/pdf/{paper_id}"

        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)

        output_path = directory / f"{paper_id}.pdf"

        response = httpx.get(
            pdf_url,
            timeout=60,
            follow_redirects=True
        )

        response.raise_for_status()

        if not response.content.startswith(b"%PDF"):
            raise ValueError("Downloaded file is not a valid PDF")

        output_path.write_bytes(response.content)

        return str(output_path)
