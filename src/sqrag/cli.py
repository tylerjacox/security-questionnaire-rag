"""CLI entry point for the Security Questionnaire RAG System."""

from __future__ import annotations

from pathlib import Path

import click

from .config import init_config, get_config
from .ingest import PDFLoader, TextChunker
from .vectorstore import VectorStore
from .rag import Retriever, ResponseGenerator
from .excel import ExcelProcessor


@click.group()
@click.option(
    "--env-file",
    type=click.Path(exists=True),
    help="Path to .env file for configuration",
)
@click.pass_context
def cli(ctx: click.Context, env_file: str | None) -> None:
    """Security Questionnaire RAG System.

    Answer security questionnaires using AI-powered retrieval from policy documents.
    """
    ctx.ensure_object(dict)
    if env_file:
        ctx.obj["env_file"] = env_file


@cli.command()
@click.option(
    "--docs-dir",
    type=click.Path(exists=True, file_okay=False, dir_okay=True),
    default="./data/policies",
    help="Directory containing policy PDF files",
)
@click.option(
    "--clear",
    is_flag=True,
    help="Clear existing documents before ingesting",
)
@click.pass_context
def ingest(ctx: click.Context, docs_dir: str, clear: bool) -> None:
    """Ingest policy documents into the vector store.

    Reads PDF files from the specified directory, chunks them,
    and stores embeddings in ChromaDB.
    """
    try:
        config = init_config(ctx.obj.get("env_file"))
    except ValueError as e:
        click.echo(f"Configuration error: {e}", err=True)
        raise SystemExit(1)

    docs_path = Path(docs_dir)

    # Initialize components
    click.echo(f"Loading PDF documents from: {docs_path}")
    pdf_loader = PDFLoader(docs_path)

    pdf_count = pdf_loader.get_pdf_count()
    if pdf_count == 0:
        click.echo(f"No PDF files found in {docs_path}", err=True)
        raise SystemExit(1)

    click.echo(f"Found {pdf_count} PDF files")

    # Initialize vector store
    click.echo(f"Initializing vector store at: {config.chroma_persist_dir}")
    vector_store = VectorStore(
        persist_dir=config.chroma_persist_dir,
        embedding_model=config.embedding_model,
    )

    if clear:
        click.echo("Clearing existing documents...")
        vector_store.clear()

    # Load documents
    click.echo("Extracting text from PDFs...")
    documents = pdf_loader.load_all()
    click.echo(f"Extracted {len(documents)} pages")

    # Chunk documents
    click.echo("Chunking documents...")
    chunker = TextChunker(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )
    chunks = chunker.chunk_documents(documents)
    click.echo(f"Created {len(chunks)} chunks")

    # Add to vector store
    click.echo("Adding chunks to vector store...")
    added = vector_store.add_chunks(chunks)
    click.echo(f"Added {added} chunks to vector store")

    # Show stats
    stats = vector_store.get_collection_stats()
    click.echo(f"\nVector store now contains {stats['document_count']} chunks")
    click.echo("Ingestion complete!")


@cli.command()
@click.argument("question")
@click.option(
    "--top-k",
    type=int,
    default=None,
    help="Number of relevant chunks to retrieve",
)
@click.option(
    "--show-context",
    is_flag=True,
    help="Show the retrieved context used for the answer",
)
@click.pass_context
def query(ctx: click.Context, question: str, top_k: int | None, show_context: bool) -> None:
    """Query the system with a single question.

    Useful for testing retrieval and response generation.
    """
    try:
        config = init_config(ctx.obj.get("env_file"))
    except ValueError as e:
        click.echo(f"Configuration error: {e}", err=True)
        raise SystemExit(1)

    # Initialize components
    vector_store = VectorStore(
        persist_dir=config.chroma_persist_dir,
        embedding_model=config.embedding_model,
    )

    stats = vector_store.get_collection_stats()
    if stats["document_count"] == 0:
        click.echo(
            "No documents in vector store. Run 'sqrag ingest' first.", err=True
        )
        raise SystemExit(1)

    retriever = Retriever(
        vector_store=vector_store,
        top_k=top_k if top_k else config.retrieval_top_k,
    )

    generator = ResponseGenerator(
        api_key=config.anthropic_api_key,
        model=config.claude_model,
    )

    # Retrieve relevant context
    click.echo("Retrieving relevant documents...")
    results = retriever.retrieve(question)
    context = retriever.format_context(results)

    if show_context:
        click.echo("\n" + "=" * 60)
        click.echo("RETRIEVED CONTEXT:")
        click.echo("=" * 60)
        click.echo(context)
        click.echo("=" * 60 + "\n")

    # Generate response
    click.echo("Generating response...")
    response = generator.generate(question, context, results)

    click.echo("\n" + "=" * 60)
    click.echo("QUESTION:")
    click.echo(question)
    click.echo("\nANSWER:")
    click.echo(response.answer)

    if response.sources:
        click.echo(f"\nSOURCES: {', '.join(response.sources)}")
    click.echo("=" * 60)


@cli.command()
@click.option(
    "--input",
    "input_file",
    type=click.Path(exists=True),
    required=True,
    help="Input Excel file with questionnaire",
)
@click.option(
    "--output",
    "output_file",
    type=click.Path(),
    required=True,
    help="Output Excel file for completed questionnaire",
)
@click.option(
    "--question-col",
    default="B",
    help="Column letter containing questions (default: B)",
)
@click.option(
    "--answer-col",
    default="C",
    help="Column letter for answers (default: C)",
)
@click.option(
    "--sources-col",
    default=None,
    help="Optional column letter for source citations",
)
@click.option(
    "--header-row",
    type=int,
    default=1,
    help="Header row number (data starts at header_row + 1)",
)
@click.option(
    "--skip-answered",
    is_flag=True,
    help="Skip questions that already have answers",
)
@click.pass_context
def answer(
    ctx: click.Context,
    input_file: str,
    output_file: str,
    question_col: str,
    answer_col: str,
    sources_col: str | None,
    header_row: int,
    skip_answered: bool,
) -> None:
    """Process a questionnaire Excel file.

    Reads questions from the input file, generates answers using RAG,
    and writes the completed questionnaire to the output file.
    """
    try:
        config = init_config(ctx.obj.get("env_file"))
    except ValueError as e:
        click.echo(f"Configuration error: {e}", err=True)
        raise SystemExit(1)

    # Initialize components
    vector_store = VectorStore(
        persist_dir=config.chroma_persist_dir,
        embedding_model=config.embedding_model,
    )

    stats = vector_store.get_collection_stats()
    if stats["document_count"] == 0:
        click.echo(
            "No documents in vector store. Run 'sqrag ingest' first.", err=True
        )
        raise SystemExit(1)

    click.echo(f"Vector store contains {stats['document_count']} document chunks")

    retriever = Retriever(
        vector_store=vector_store,
        top_k=config.retrieval_top_k,
    )

    generator = ResponseGenerator(
        api_key=config.anthropic_api_key,
        model=config.claude_model,
    )

    # Load questionnaire
    click.echo(f"Loading questionnaire from: {input_file}")
    excel_processor = ExcelProcessor(
        input_path=input_file,
        question_col=question_col,
        answer_col=answer_col,
        sources_col=sources_col,
        header_row=header_row,
    )

    questions = excel_processor.read_questions()
    click.echo(f"Found {len(questions)} questions")

    if skip_answered:
        questions = [q for q in questions if not q.existing_answer]
        click.echo(f"Processing {len(questions)} unanswered questions")

    if not questions:
        click.echo("No questions to process.")
        return

    # Process each question
    from .excel.processor import Answer

    answers = []
    with click.progressbar(questions, label="Processing questions") as bar:
        for question in bar:
            # Retrieve context
            results = retriever.retrieve(question.text)
            context = retriever.format_context(results)

            # Generate response
            response = generator.generate(question.text, context, results)

            answers.append(
                Answer(
                    row_number=question.row_number,
                    text=response.answer,
                    sources=response.sources,
                )
            )

    # Write answers
    click.echo("Writing answers to output file...")
    excel_processor.write_answers(answers)
    saved_path = excel_processor.save(output_file)
    excel_processor.close()

    click.echo(f"\nCompleted questionnaire saved to: {saved_path}")
    click.echo(f"Processed {len(answers)} questions")


@cli.command()
@click.pass_context
def stats(ctx: click.Context) -> None:
    """Show statistics about the vector store."""
    try:
        config = init_config(ctx.obj.get("env_file"))
    except ValueError as e:
        click.echo(f"Configuration error: {e}", err=True)
        raise SystemExit(1)

    vector_store = VectorStore(
        persist_dir=config.chroma_persist_dir,
        embedding_model=config.embedding_model,
    )

    stats = vector_store.get_collection_stats()

    click.echo("Vector Store Statistics")
    click.echo("=" * 40)
    click.echo(f"Collection: {stats['collection_name']}")
    click.echo(f"Documents: {stats['document_count']} chunks")
    click.echo(f"Embedding model: {stats['embedding_model']}")
    click.echo(f"Persist directory: {stats['persist_dir']}")


if __name__ == "__main__":
    cli()
