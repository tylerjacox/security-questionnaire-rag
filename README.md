# Security Questionnaire RAG System (sqrag)

A Python CLI tool that uses RAG (Retrieval Augmented Generation) to answer security questionnaires by referencing policy documents. Reads questions from Excel, retrieves relevant policy context, and generates CISO-level responses using Claude.

## Features

- **PDF Ingestion**: Extract and chunk text from 100+ policy documents
- **Vector Search**: Fast semantic search using ChromaDB and sentence-transformers
- **AI Responses**: Generate professional CISO-level responses using Claude
- **Excel Processing**: Read questions from and write answers to Excel files
- **Source Citations**: Track which policy documents were used for each answer

## Installation

```bash
cd security-questionnaire-rag
pip install -e .
```

For development:
```bash
pip install -e ".[dev]"
```

## Configuration

Create a `.env` file in your project root or set environment variables:

```env
ANTHROPIC_API_KEY=sk-ant-...
CHROMA_PERSIST_DIR=./data/vectorstore
EMBEDDING_MODEL=all-MiniLM-L6-v2
CHUNK_SIZE=500
CHUNK_OVERLAP=50
RETRIEVAL_TOP_K=5
CLAUDE_MODEL=claude-sonnet-4-20250514
```

Required:
- `ANTHROPIC_API_KEY`: Your Anthropic API key

Optional (with defaults shown):
- `CHROMA_PERSIST_DIR`: Where to store the vector database
- `EMBEDDING_MODEL`: Sentence transformer model for embeddings
- `CHUNK_SIZE`: Target chunk size in tokens
- `CHUNK_OVERLAP`: Overlap between chunks
- `RETRIEVAL_TOP_K`: Number of chunks to retrieve
- `CLAUDE_MODEL`: Claude model to use for generation

## Usage

### 1. Ingest Policy Documents

Place your PDF policy documents in `./data/policies/` (or specify another directory):

```bash
# Ingest all PDFs from default directory
sqrag ingest

# Ingest from a specific directory
sqrag ingest --docs-dir /path/to/policies

# Clear existing documents and re-ingest
sqrag ingest --clear
```

### 2. Test with a Single Query

```bash
# Ask a single question
sqrag query "What is our password policy?"

# Show the retrieved context
sqrag query "What is our password policy?" --show-context

# Adjust number of retrieved chunks
sqrag query "What is our password policy?" --top-k 10
```

### 3. Process a Questionnaire

```bash
# Process questionnaire with default columns (questions in B, answers in C)
sqrag answer --input questionnaire.xlsx --output completed.xlsx

# Specify column mappings
sqrag answer \
  --input questionnaire.xlsx \
  --output completed.xlsx \
  --question-col B \
  --answer-col C \
  --sources-col D

# Skip questions that already have answers
sqrag answer \
  --input questionnaire.xlsx \
  --output completed.xlsx \
  --skip-answered

# Specify header row (data starts on next row)
sqrag answer \
  --input questionnaire.xlsx \
  --output completed.xlsx \
  --header-row 2
```

### 4. View Statistics

```bash
sqrag stats
```

## Project Structure

```
security-questionnaire-rag/
├── pyproject.toml
├── README.md
├── src/
│   └── sqrag/
│       ├── __init__.py
│       ├── cli.py              # CLI entry point
│       ├── config.py           # Configuration management
│       ├── ingest/
│       │   ├── __init__.py
│       │   ├── pdf_loader.py   # PDF parsing
│       │   └── chunker.py      # Text chunking
│       ├── vectorstore/
│       │   ├── __init__.py
│       │   └── store.py        # ChromaDB operations
│       ├── rag/
│       │   ├── __init__.py
│       │   ├── retriever.py    # Document retrieval
│       │   └── generator.py    # Claude response generation
│       └── excel/
│           ├── __init__.py
│           └── processor.py    # Excel read/write
├── data/
│   └── policies/               # Place PDF files here
└── tests/
```

## How It Works

1. **Document Ingestion**: PDFs are loaded, text is extracted page by page, then split into overlapping chunks (~500 tokens each).

2. **Embedding & Storage**: Each chunk is embedded using sentence-transformers and stored in ChromaDB for fast semantic search.

3. **Question Processing**: For each question, the system retrieves the most relevant chunks based on semantic similarity.

4. **Response Generation**: Claude generates a professional CISO-level response using the retrieved context, citing relevant policies.

## Example Response Format

When answering questions, the system generates responses like:

> Our password policy requires a minimum of 12 characters including uppercase, lowercase, numbers, and special characters. Passwords must be changed every 90 days and cannot match any of the previous 12 passwords used.
>
> Reference: Information Security Policy, Page 15

If information is not found in the policies:

> This is not explicitly covered in our current policies. Industry best practice recommends implementing multi-factor authentication for all remote access. This should be addressed in a future policy update.

## Tips

- **Document Quality**: Better formatted PDFs produce better results
- **Chunk Size**: Adjust based on your documents; larger chunks preserve more context but may include irrelevant information
- **Top-K**: More chunks provide more context but may introduce noise
- **Review Answers**: Always review generated answers before submitting questionnaires
