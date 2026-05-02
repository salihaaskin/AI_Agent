import json
import os
from openai import OpenAI
import chromadb
from dotenv import load_dotenv

load_dotenv()


client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="instruction_manuel")

EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4.1-mini"


def load_chunks(path):
    chunks = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            item = json.loads(line)

            text = str(item.get("text", "")).strip()
            if not text:
                continue

            chunks.append({
                "id": item["chunk_id"],
                "text": text,
                "source_file": item.get("source_file", ""),
                "page": item.get("page", ""),
                "doc_id": item.get("doc_id", ""),
                "section_title": item.get("section_title", ""),
                "content_type": item.get("content_type", "")
            })

    return chunks


def get_embeddings(texts):
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts
    )
    return [x.embedding for x in sorted(response.data, key=lambda x: x.index)]


def clean_metadata_value(value):
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def index_data(chunks):
    texts = [c["text"] for c in chunks]
    ids = [c["id"] for c in chunks]

    metas = []
    for c in chunks:
        metas.append({
            "source_file": clean_metadata_value(c.get("source_file")),
            "page": clean_metadata_value(c.get("page")),
            "doc_id": clean_metadata_value(c.get("doc_id")),
            "section_title": clean_metadata_value(c.get("section_title")),
            "content_type": clean_metadata_value(c.get("content_type")),
        })

    embeddings = get_embeddings(texts)

    collection.add(
        ids=ids,
        documents=texts,
        metadatas=metas,
        embeddings=embeddings
    )

def retrieve(query, top_k=5):
    query_embedding = client.embeddings.create(
        model=EMBED_MODEL,
        input=query
    ).data[0].embedding

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]

    return [{"text": d, "meta": m} for d, m in zip(docs, metas)]


def answer_question(question):
    retrieved = retrieve(question, top_k=3)

    context = "\n\n".join([r["text"] for r in retrieved])

    prompt = f"""
Answer ONLY using the provided context.
If the answer is not in the context, say:
"I don't have enough context to answer this question."

Do NOT use prior knowledge.
Do NOT guess.
Context:
{context}

Question:
{question}
"""

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    return response.choices[0].message.content, retrieved


if __name__ == "__main__":
    chunks = load_chunks(r"C:\Users\salih\Projects\AI Agent\Versions\chunks.jsonl")

    if collection.count() == 0:
        index_data(chunks)
        print("Indexed into Chroma!")

    while True:
        q = input("\nQuestion: ")
        if q.lower() in ["exit", "quit"]:
            break

        answer, retrieved = answer_question(q)

        print("\nAnswer:\n", answer)
        print("\nRetrieved chunks:")
        for r in retrieved:
            print(r["meta"])
            print(r["text"][:300])
            print("-" * 50)