# Task 03 — Retrieval-Augmented Answers (RAG)

**Author:** Aakash Subramaniyan V  
**Platform:** UpStartInterns  
**Task due date:** 22 December 2026

## Project brief

Answer questions from your own documents instead of relying on a model's general memory.

## Features

- Loads local `.txt` and `.md` documents.
- Splits documents into overlapping text chunks.
- Creates TF-IDF vector embeddings for document chunks and queries.
- Uses cosine similarity to retrieve the most relevant passages.
- Displays the retrieved passages with source filename and chunk number.
- Builds an extractive answer only from retrieved document sentences.
- Returns an honest "not found in the provided documents" response when retrieval confidence is too low.
- Uses only Python's standard library: no API key or external package is required.

## Project structure

```text
Task-03-Retrieval-Augmented-Answers/
├── rag_assistant.py
├── README.md
└── documents/
    └── sample_company_policy.txt
```

## Requirements

- Python 3.10 or newer
- No third-party Python packages

## How to run

1. Download or clone this repository.
2. Put your own `.txt` or `.md` files inside the `documents/` folder.
3. Open a terminal in the project folder.
4. Run:

```bash
python rag_assistant.py
```

Optional settings:

```bash
python rag_assistant.py --docs documents --top-k 3 --min-score 0.08
```

## Example

The sample document says that the company provides 12 days of annual leave.

```text
Question: How many annual leave days are provided?

Answer:
The company provides 12 days of annual leave.

Sources:
- sample_company_policy.txt (chunk 1)
```

If you ask something not supported by the documents, the program responds:

```text
I couldn't find that information in the provided documents.
Please add a relevant document and try again.
```

## How it works

1. **Load:** Read supported files from the documents folder.
2. **Chunk:** Split long documents into overlapping word chunks.
3. **Embed:** Represent each chunk as a TF-IDF vector.
4. **Retrieve:** Compare the question vector with chunk vectors using cosine similarity.
5. **Answer:** Select relevant sentences from the retrieved passages.
6. **Cite:** Display the source filename and chunk number for traceability.
7. **Fallback:** Refuse to invent an answer when no passage meets the minimum similarity threshold.

## Important note

This is a lightweight, extractive RAG implementation. It demonstrates document chunking, vector-based retrieval, grounded answers, source citations, and a not-found fallback. It does not use a generative LLM; the answer is assembled from sentences in retrieved passages.
