This project builds a Retrieval-Augmented Generation (RAG) system to answer questions using OSHA construction safety documents.

indexes document chunks (JSONL)
retrieves relevant context using Chroma
generates answers with OpenAI
evaluates performance with automated metrics

⚙️ Pipeline
Chunks → Embeddings → Chroma → Retriever → LLM → Evaluation

📂 Structure
plain.py        # RAG pipeline (interactive)
evaluate.py     # evaluation script
chunks.jsonl    # document chunks
questions.csv   # test questions
evaluation_results.csv
chroma_db/

⚠️ Principle
Answer ONLY from retrieved context
Otherwise: "I don't have enough context"

🔍 Key Insight
High answer accuracy with lower retrieval accuracy
→ model sometimes relies on prior knowledge
→ retrieval needs improvement

🧠 Summary

End-to-end RAG system with:

retrieval
generation
evaluation

Focus: understanding and improving RAG accuracy 
