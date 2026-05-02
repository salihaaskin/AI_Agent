import json
from pathlib import Path
import uuid

INPUT_FILE = Path("cleaned_pages/cleaned_pages.jsonl")
OUTPUT_FILE = Path("chunks/chunks.jsonl")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)


CHUNK_SIZE = 500  # words
OVERLAP = 100


def split_into_chunks(text, chunk_size=500, overlap=100):
    words = text.split()
    chunks = []

    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)

        chunks.append(chunk_text)

        start += chunk_size - overlap

    return chunks


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as infile, \
         open(OUTPUT_FILE, "w", encoding="utf-8") as outfile:

        for line in infile:
            record = json.loads(line)

            text = record["clean_text"]
            chunks = split_into_chunks(text, CHUNK_SIZE, OVERLAP)

            for i, chunk in enumerate(chunks):
                chunk_record = {
                    "chunk_id": str(uuid.uuid4()),
                    "doc_id": record["doc_id"],
                    "source_file": record["source_file"],
                    "page": record["page"],
                    "section_title": record["section_title"],
                    "content_type": record["content_type"],
                    "text": chunk,
                }

                outfile.write(json.dumps(chunk_record, ensure_ascii=False) + "\n")

    print(f"Chunks saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()