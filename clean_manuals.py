import re
import json
from pathlib import Path
from collections import Counter, defaultdict
import fitz  # PyMuPDF


# Configuration
INPUT_DIR = Path(".")
OUTPUT_DIR = Path("Raw_PDFs/cleaned_pages")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

JSONL_PATH = OUTPUT_DIR / "cleaned_pages.jsonl"


# Helpers
def normalize_unicode(text: str) -> str:
    replacements = {
        "\u00a0": " ",   # non-breaking space
        "\u2022": "-",   # bullet
        "\u2023": "-",
        "\u25e6": "-",
        "\u2043": "-",
        "\u2219": "-",
        "\t": " ",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def collapse_whitespace(text: str) -> str:
    # Remove trailing spaces on each line
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(lines)

    # Replace multiple spaces with one
    text = re.sub(r"[ ]{2,}", " ", text)

    # Replace too many blank lines with max two
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def normalize_warning_labels(text: str) -> str:
    # Normalize WARNING : -> WARNING:
    text = re.sub(r"\b(WARNING|CAUTION|NOTE|DANGER)\s*:\s*", r"\1: ", text, flags=re.IGNORECASE)

    # Optionally force uppercase on safety labels
    def repl(match):
        label = match.group(1).upper()
        return f"{label}: "

    text = re.sub(r"\b(warning|caution|note|danger):\s*", repl, text, flags=re.IGNORECASE)
    return text


def normalize_numbered_lists(text: str) -> str:
    # 1) Stop work -> 1. Stop work
    text = re.sub(r"(?m)^\s*(\d+)\)\s*", r"\1. ", text)

    # If extractor split "1)" onto one line and text is on next line:
    # 1)
    # Stop work
    text = re.sub(r"(?m)^\s*(\d+)\)\s*\n\s*", r"\1. ", text)
    return text


def normalize_bullets(text: str) -> str:
    # Normalize common bullet markers to "- "
    text = re.sub(r"(?m)^\s*[•▪◦·]\s*", "- ", text)
    text = re.sub(r"(?m)^\s*-\s*", "- ", text)
    return text


def remove_page_number_lines(text: str) -> str:
    patterns = [
        r"(?mi)^\s*page\s+\d+\s+(of|/)\s+\d+\s*$",
        r"(?mi)^\s*\d+\s*$",  # risky if used alone; keep only if page is otherwise noisy
    ]

    lines = text.splitlines()
    cleaned = []

    for line in lines:
        stripped = line.strip()
        if re.fullmatch(r"(?i)page\s+\d+\s+(of|/)\s+\d+", stripped):
            continue
        cleaned.append(line)

    return "\n".join(cleaned)


def fix_hyphenated_linebreaks(text: str) -> str:
    # Example:
    # excava-
    # tions -> excavations
    #
    # This joins word fragments across a newline.
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)
    return text


def merge_wrapped_lines(text: str) -> str:
    """
    Join lines that are likely part of the same sentence.
    Keep blank lines and list/headings intact.
    """
    lines = text.splitlines()
    merged = []
    i = 0

    while i < len(lines):
        current = lines[i].strip()

        if not current:
            merged.append("")
            i += 1
            continue

        # Keep heading-like or list-like lines separate
        if is_heading_line(current) or is_list_line(current):
            merged.append(current)
            i += 1
            continue

        # Merge subsequent wrapped lines
        buffer = current
        i += 1

        while i < len(lines):
            nxt = lines[i].strip()

            if not nxt:
                break

            if is_heading_line(nxt) or is_list_line(nxt):
                break

            # Stop merging if current line looks like a sentence end
            if re.search(r"[.:;!?]$", buffer):
                break

            # Merge if next line looks like continuation
            if looks_like_continuation(buffer, nxt):
                buffer += " " + nxt
                i += 1
            else:
                break

        merged.append(buffer)

    return "\n".join(merged)


def looks_like_continuation(prev_line: str, next_line: str) -> bool:
    if not prev_line:
        return False
    if re.search(r"[.:;!?]$", prev_line):
        return False
    if next_line.startswith("- "):
        return False
    if re.match(r"^\d+\.\s+", next_line):
        return False
    return True


def is_list_line(line: str) -> bool:
    return bool(
        re.match(r"^\d+\.\s+", line)
        or re.match(r"^- ", line)
    )


def is_heading_line(line: str) -> bool:
    """
    Heuristic heading detection.
    """
    if len(line) > 120:
        return False

    # numbered headings: 4.2 Excavation Safety
    if re.match(r"^\d+(\.\d+)*\s+[A-Z]", line):
        return True

    # uppercase short lines
    if line.isupper() and len(line.split()) <= 10:
        return True

    # title case short lines with no ending punctuation
    if (
        len(line.split()) <= 10
        and not re.search(r"[.:;!?]$", line)
        and sum(word[:1].isupper() for word in line.split()) >= max(1, len(line.split()) - 1)
    ):
        return True

    return False


def remove_adjacent_duplicate_lines(text: str) -> str:
    lines = text.splitlines()
    result = []
    prev_norm = None

    for line in lines:
        norm = re.sub(r"\s+", " ", line.strip().lower())
        if norm and norm == prev_norm:
            continue
        result.append(line)
        prev_norm = norm if norm else prev_norm

    return "\n".join(result)


def extract_revision_date(text: str) -> str | None:
    patterns = [
        r"(?i)\b(?:revision|rev\.?|effective date|issued|updated)\s*[:\-]?\s*([A-Za-z]+\s+\d{1,2},\s+\d{4})",
        r"(?i)\b(?:revision|rev\.?|effective date|issued|updated)\s*[:\-]?\s*(\d{1,2}/\d{1,2}/\d{2,4})",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip()
    return None


def detect_content_type(text: str) -> str:
    upper = text.upper()

    if "WARNING:" in upper or "CAUTION:" in upper or "DANGER:" in upper:
        if re.search(r"(?m)^\d+\.\s+", text):
            return "warning_procedure"
        return "warning"

    if re.search(r"(?m)^\d+\.\s+", text):
        return "procedure"

    if re.search(r"(?m)^- ", text):
        return "checklist"

    return "body_text"


def extract_section_title(text: str) -> tuple[str | None, str | None]:
    """
    Return (section_id, section_title)
    Looks at first few non-empty lines.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    for line in lines[:8]:
        m = re.match(r"^(\d+(?:\.\d+)*)\s+(.+)$", line)
        if m:
            return m.group(1), m.group(2).strip()

    for line in lines[:8]:
        if is_heading_line(line):
            return None, line

    return None, None



# Header/footer detection
def collect_page_edge_lines(pdf_path: Path, max_pages: int = 50):
    """
    Collect first 2 and last 2 non-empty lines from pages.
    Used to detect repeated headers/footers.
    """
    doc = fitz.open(pdf_path)
    edge_lines = []

    for page_index in range(min(len(doc), max_pages)):
        text = doc[page_index].get_text("text")
        text = normalize_unicode(text)
        lines = [line.strip() for line in text.splitlines() if line.strip()]

        if not lines:
            continue

        top = lines[:2]
        bottom = lines[-2:] if len(lines) >= 2 else lines[-1:]

        edge_lines.extend(("top", line) for line in top)
        edge_lines.extend(("bottom", line) for line in bottom)

    doc.close()
    return edge_lines


def detect_repeated_headers_footers(pdf_path: Path, threshold_ratio: float = 0.3):
    """
    Detect lines repeated across many pages.
    """
    doc = fitz.open(pdf_path)
    num_pages = len(doc)
    doc.close()

    edge_lines = collect_page_edge_lines(pdf_path)
    counter = Counter(line for _, line in edge_lines)

    repeated = set()
    min_count = max(2, int(num_pages * threshold_ratio))

    for line, count in counter.items():
        if count >= min_count:
            # avoid removing likely real headings by requiring somewhat repetitive edge placement
            if len(line) < 120:
                repeated.add(line)

    return repeated


def remove_repeated_edge_noise(text: str, repeated_lines: set[str]) -> str:
    lines = text.splitlines()
    cleaned = []
    for line in lines:
        if line.strip() in repeated_lines:
            continue
        cleaned.append(line)
    return "\n".join(cleaned)



# Main page cleaning
def clean_page_text(raw_text: str, repeated_lines: set[str]) -> str:
    text = raw_text
    text = normalize_unicode(text)
    text = remove_repeated_edge_noise(text, repeated_lines)
    text = remove_page_number_lines(text)
    text = fix_hyphenated_linebreaks(text)
    text = normalize_numbered_lists(text)
    text = normalize_bullets(text)
    text = normalize_warning_labels(text)
    text = merge_wrapped_lines(text)
    text = remove_adjacent_duplicate_lines(text)
    text = collapse_whitespace(text)
    return text



# PDF processing
def process_pdf(pdf_path: Path, jsonl_file):
    repeated_lines = detect_repeated_headers_footers(pdf_path)

    doc = fitz.open(pdf_path)

    doc_title = pdf_path.stem
    revision_date = None

    for page_index in range(len(doc)):
        page = doc[page_index]
        raw_text = page.get_text("text")

        if not raw_text.strip():
            continue

        clean_text = clean_page_text(raw_text, repeated_lines)

        if not revision_date:
            revision_date = extract_revision_date(raw_text) or extract_revision_date(clean_text)

        section_id, section_title = extract_section_title(clean_text)
        content_type = detect_content_type(clean_text)

        record = {
            "doc_id": doc_title.lower().replace(" ", "_"),
            "doc_title": doc_title,
            "source_file": pdf_path.name,
            "revision_date": revision_date,
            "page": page_index + 1,
            "section_id": section_id,
            "section_title": section_title,
            "content_type": content_type,
            "raw_text": raw_text.strip(),
            "clean_text": clean_text,
        }

        jsonl_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    doc.close()


def main():
    pdf_files = sorted(INPUT_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in {INPUT_DIR.resolve()}")
        return

    with open(JSONL_PATH, "w", encoding="utf-8") as f:
        for pdf_path in pdf_files:
            print(f"Processing: {pdf_path.name}")
            process_pdf(pdf_path, f)

    print(f"\nDone. Output written to: {JSONL_PATH.resolve()}")


if __name__ == "__main__":
    main()