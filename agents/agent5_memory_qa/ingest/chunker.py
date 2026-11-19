"""Structure-aware markdown chunker, table-preserving splitter, and dedicated chunk builder."""

import hashlib
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from models.agent5_models import Chunk, ChunkMetadata


def estimate_tokens(text: str) -> int:
    """Estimates tokens based on words and punctuation (approx 1.3 tokens per word)."""
    words = re.findall(r"\S+", text)
    return max(1, int(len(words) * 1.3))


def has_numeric_tokens(text: str) -> bool:
    """Checks if text contains numeric characters."""
    return bool(re.search(r"\b\d+(?:\.\d+)?%?\b", text))


def compute_hash(text: str) -> str:
    """Computes MD5 hash of normalized text."""
    normalized = " ".join(text.strip().split())
    return hashlib.md5(normalized.encode("utf-8")).hexdigest()


class MarkdownChunker:
    def __init__(
        self,
        target_tokens: int = 350,
        max_tokens: int = 800,
        overlap_pct: float = 0.12,
    ):
        self.target_tokens = target_tokens
        self.max_tokens = max_tokens
        self.overlap_pct = overlap_pct

    def split_markdown_into_sections(self, markdown_text: str) -> List[Tuple[str, str]]:
        """
        Splits markdown text on headers (#, ##, ###).
        Returns list of (section_path, section_content).
        """
        lines = markdown_text.splitlines()
        sections: List[Tuple[str, str]] = []

        current_header_stack: List[Tuple[int, str]] = []
        current_lines: List[str] = []

        header_re = re.compile(r"^(#{1,6})\s+(.+)$")

        def get_current_path() -> str:
            if not current_header_stack:
                return "root"
            return " > ".join(h[1].strip() for h in current_header_stack)

        for line in lines:
            m = header_re.match(line)
            if m:
                level = len(m.group(1))
                title = m.group(2).strip()

                # Flush prior section lines
                content = "\n".join(current_lines).strip()
                if content:
                    sections.append((get_current_path(), content))
                    current_lines = []

                # Adjust header stack
                while current_header_stack and current_header_stack[-1][0] >= level:
                    current_header_stack.pop()
                current_header_stack.append((level, title))
            else:
                current_lines.append(line)

        # Flush final lines
        content = "\n".join(current_lines).strip()
        if content:
            sections.append((get_current_path(), content))

        return sections

    def _split_table_if_needed(self, table_text: str) -> List[str]:
        """
        Splits long markdown tables by rows without splitting mid-row,
        repeating the table header row on each split.
        """
        lines = [line.strip() for line in table_text.strip().splitlines() if line.strip()]
        if len(lines) <= 3:
            return [table_text]

        # First line is header, second line is separator |---|
        header_line = lines[0]
        separator_line = lines[1] if lines[1].startswith("|") and "-" in lines[1] else "|---|"
        data_rows = lines[2:] if lines[1].startswith("|") and "-" in lines[1] else lines[1:]

        chunks: List[str] = []
        current_rows: List[str] = []

        for row in data_rows:
            current_rows.append(row)
            candidate = f"{header_line}\n{separator_line}\n" + "\n".join(current_rows)
            if estimate_tokens(candidate) >= self.target_tokens:
                chunks.append(candidate)
                current_rows = []

        if current_rows:
            final_table = f"{header_line}\n{separator_line}\n" + "\n".join(current_rows)
            chunks.append(final_table)

        return chunks if chunks else [table_text]

    def chunk_section(self, section_path: str, content: str) -> List[str]:
        """
        Chunks section content respecting tables, token budgets, and paragraphs.
        """
        # Check if content has a large table
        if "|---" in content or "| ---" in content:
            # Separate table from prose
            paragraphs = content.split("\n\n")
            result_chunks: List[str] = []
            prose_buffer: List[str] = []

            for p in paragraphs:
                p_strip = p.strip()
                if ("|---" in p_strip or "| ---" in p_strip) and "\n|" in p_strip:
                    # Flush prose buffer
                    if prose_buffer:
                        result_chunks.extend(self._chunk_prose("\n\n".join(prose_buffer)))
                        prose_buffer = []
                    # Process table
                    result_chunks.extend(self._split_table_if_needed(p_strip))
                else:
                    prose_buffer.append(p_strip)

            if prose_buffer:
                result_chunks.extend(self._chunk_prose("\n\n".join(prose_buffer)))

            return result_chunks

        return self._chunk_prose(content)

    def _chunk_prose(self, text: str) -> List[str]:
        """Splits prose text into chunks with 10-15% overlap on long sections."""
        # Bounded word windows also handle a long paragraph without sentence
        # punctuation. The draft lost buffered paragraphs in its overflow path.
        words = text.split()
        if not words:
            return []
        window = max(1, int(min(self.target_tokens, self.max_tokens) / 1.3))
        if len(words) <= window:
            return [text.strip()]
        overlap = min(window - 1, max(0, int(window * self.overlap_pct)))
        chunks = []
        start = 0
        while start < len(words):
            end = min(len(words), start + window)
            chunks.append(" ".join(words[start:end]))
            if end == len(words):
                break
            start = end - overlap
        return chunks

