"""Excel file processing for questionnaire input/output."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from openpyxl import load_workbook, Workbook
from openpyxl.utils import column_index_from_string, get_column_letter


@dataclass
class Question:
    """Represents a question from the questionnaire."""

    row_number: int
    text: str
    existing_answer: str | None = None


@dataclass
class Answer:
    """Represents an answer to be written."""

    row_number: int
    text: str
    sources: list[str] | None = None


class ExcelProcessor:
    """Process Excel questionnaire files."""

    def __init__(
        self,
        input_path: Path | str,
        question_col: str = "B",
        answer_col: str = "C",
        sources_col: str | None = None,
        header_row: int = 1,
    ):
        """Initialize the Excel processor.

        Args:
            input_path: Path to the input Excel file.
            question_col: Column letter containing questions.
            answer_col: Column letter for answers.
            sources_col: Optional column letter for source citations.
            header_row: Row number of the header (data starts at header_row + 1).
        """
        self.input_path = Path(input_path)
        self.question_col = question_col.upper()
        self.answer_col = answer_col.upper()
        self.sources_col = sources_col.upper() if sources_col else None
        self.header_row = header_row

        # Convert column letters to indices (1-based)
        self.question_col_idx = column_index_from_string(self.question_col)
        self.answer_col_idx = column_index_from_string(self.answer_col)
        self.sources_col_idx = (
            column_index_from_string(self.sources_col) if self.sources_col else None
        )

        self._workbook: Workbook | None = None
        self._sheet = None

    def load(self) -> None:
        """Load the workbook."""
        self._workbook = load_workbook(self.input_path)
        self._sheet = self._workbook.active

    def read_questions(self, start_row: int | None = None) -> list[Question]:
        """Read questions from the questionnaire.

        Args:
            start_row: Optional row to start reading from.
                      Defaults to header_row + 1.

        Returns:
            List of Question objects.
        """
        if self._workbook is None:
            self.load()

        questions = []
        start = start_row if start_row else self.header_row + 1

        for row_num in range(start, self._sheet.max_row + 1):
            question_cell = self._sheet.cell(row=row_num, column=self.question_col_idx)
            question_text = question_cell.value

            # Skip empty rows
            if not question_text or str(question_text).strip() == "":
                continue

            # Check for existing answer
            existing_answer = None
            answer_cell = self._sheet.cell(row=row_num, column=self.answer_col_idx)
            if answer_cell.value:
                existing_answer = str(answer_cell.value)

            questions.append(
                Question(
                    row_number=row_num,
                    text=str(question_text).strip(),
                    existing_answer=existing_answer,
                )
            )

        return questions

    def write_answer(self, answer: Answer) -> None:
        """Write an answer to the spreadsheet.

        Args:
            answer: Answer object with row number and text.
        """
        if self._workbook is None:
            self.load()

        # Write the answer
        self._sheet.cell(row=answer.row_number, column=self.answer_col_idx).value = (
            answer.text
        )

        # Write sources if configured
        if self.sources_col_idx and answer.sources:
            sources_text = ", ".join(answer.sources)
            self._sheet.cell(
                row=answer.row_number, column=self.sources_col_idx
            ).value = sources_text

    def write_answers(self, answers: list[Answer]) -> None:
        """Write multiple answers to the spreadsheet.

        Args:
            answers: List of Answer objects.
        """
        for answer in answers:
            self.write_answer(answer)

    def save(self, output_path: Path | str | None = None) -> Path:
        """Save the workbook.

        Args:
            output_path: Optional path for output file.
                        If not provided, overwrites the input file.

        Returns:
            Path where the file was saved.
        """
        if self._workbook is None:
            raise ValueError("No workbook loaded. Call load() first.")

        save_path = Path(output_path) if output_path else self.input_path
        self._workbook.save(save_path)
        return save_path

    def get_stats(self) -> dict:
        """Get statistics about the questionnaire.

        Returns:
            Dictionary with questionnaire statistics.
        """
        if self._workbook is None:
            self.load()

        questions = self.read_questions()
        answered = sum(1 for q in questions if q.existing_answer)

        return {
            "total_questions": len(questions),
            "answered": answered,
            "unanswered": len(questions) - answered,
            "question_column": self.question_col,
            "answer_column": self.answer_col,
        }

    def close(self) -> None:
        """Close the workbook."""
        if self._workbook:
            self._workbook.close()
            self._workbook = None
            self._sheet = None
