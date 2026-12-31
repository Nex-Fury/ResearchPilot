import re


class TextChunker:
    """Pack whole sentences/lines into chunks of at most chunk_size characters,
    repeating up to `overlap` characters of whole units between neighbours.
    """

    # A paragraph break, a sentence end (not after common abbreviations),
    # or a line break (keeps table rows and checklist lines intact).
    BOUNDARY = re.compile(
        r"(\n\s*\n"
        r"|(?<=[.!?])(?<!e\.g\.)(?<!i\.e\.)(?<!al\.)(?<!vs\.)(?<!Fig\.)\s+"
        r"|\n)"
    )

    def __init__(self, chunk_size=1000, overlap=200):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be between 0 and chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def _units(self, text):
        """Return (unit, separator_before) pairs, each unit <= chunk_size."""
        parts = self.BOUNDARY.split(text)
        units, separator = [], ""
        for i in range(0, len(parts), 2):
            unit = parts[i].strip()
            if unit:
                # Break an oversized unit between words where possible.
                while len(unit) > self.chunk_size:
                    cut = unit.rfind(" ", 0, self.chunk_size + 1)
                    cut = cut if cut > 0 else self.chunk_size
                    units.append((unit[:cut].strip(), separator))
                    unit, separator = unit[cut:].strip(), " "
                units.append((unit, separator))
            if i + 1 < len(parts):
                raw = parts[i + 1]
                separator = (
                    "\n\n" if raw.count("\n") > 1
                    else "\n" if "\n" in raw
                    else " "
                )
        return units

    @staticmethod
    def _join(units):
        return "".join(
            (sep if i else "") + unit for i, (unit, sep) in enumerate(units)
        )

    def _tail(self, units):
        """Trailing context for the next chunk, never cut mid-word."""
        tail = []
        for item in reversed(units):
            if len(self._join([item] + tail)) > self.overlap:
                break
            tail.insert(0, item)
        if not tail and self.overlap:
            text = self._join(units)
            if len(text) > self.overlap:
                piece = text[-self.overlap - 1:]
                space = piece.find(" ")
                piece = piece[space + 1:] if space >= 0 else ""
                if piece:
                    tail = [(piece, " ")]
        return tail

    def split_text(self, text: str):
        text = re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n")).strip()
        if not text:
            return []

        chunks, current = [], []
        for item in self._units(text):
            if current and len(self._join(current + [item])) > self.chunk_size:
                chunks.append(self._join(current))
                current = self._tail(current)
                # Drop the overlap if it would push the chunk over the limit.
                if current and len(self._join(current + [item])) > self.chunk_size:
                    current = []
            current.append(item)

        if current:
            chunks.append(self._join(current))
        return chunks
