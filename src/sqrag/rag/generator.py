"""Response generation using Claude."""

from __future__ import annotations

from dataclasses import dataclass

import anthropic

from .retriever import RetrievalResult


SYSTEM_PROMPT = """You are a CISO (Chief Information Security Officer) responding to a security questionnaire. Your responses should be professional, accurate, and based on the organization's actual security policies.

Guidelines:
- Answer based ONLY on the provided policy documents
- Be concise and direct
- Use professional language appropriate for security assessments
- Reference specific policies when applicable
- If information is not found in the policies, clearly state this

Response format:
- Provide a direct answer to the question
- If applicable, cite the relevant policy document(s)
- Keep responses focused and avoid unnecessary elaboration

If the policies don't contain relevant information, respond with:
"This is not explicitly covered in our current policies. [Then provide a brief note about general industry practice or suggest this should be addressed.]"
"""


@dataclass
class GeneratedResponse:
    """Generated response with metadata."""

    answer: str
    sources: list[str]
    question: str
    context_used: str


class ResponseGenerator:
    """Generate responses using Claude with RAG context."""

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-20250514",
        max_tokens: int = 1024,
    ):
        """Initialize the response generator.

        Args:
            api_key: Anthropic API key.
            model: Claude model to use.
            max_tokens: Maximum tokens in response.
        """
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.max_tokens = max_tokens

    def generate(
        self,
        question: str,
        context: str,
        retrieval_results: list[RetrievalResult] | None = None,
    ) -> GeneratedResponse:
        """Generate a response for a security question.

        Args:
            question: The security questionnaire question.
            context: Formatted context from retrieved documents.
            retrieval_results: Optional list of retrieval results for source tracking.

        Returns:
            GeneratedResponse with the answer and metadata.
        """
        user_prompt = f"""CONTEXT FROM POLICIES:
{context}

QUESTION: {question}

Please provide a professional response based on the policy documents above."""

        message = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[
                {"role": "user", "content": user_prompt},
            ],
        )

        answer = message.content[0].text

        # Extract sources from retrieval results
        sources = []
        if retrieval_results:
            sources = list(set(r.source for r in retrieval_results))

        return GeneratedResponse(
            answer=answer,
            sources=sources,
            question=question,
            context_used=context,
        )

    def generate_batch(
        self,
        questions: list[str],
        contexts: list[str],
        retrieval_results_list: list[list[RetrievalResult]] | None = None,
    ) -> list[GeneratedResponse]:
        """Generate responses for multiple questions.

        Args:
            questions: List of questions.
            contexts: List of contexts (one per question).
            retrieval_results_list: Optional list of retrieval results per question.

        Returns:
            List of GeneratedResponse objects.
        """
        responses = []

        for i, (question, context) in enumerate(zip(questions, contexts)):
            retrieval_results = None
            if retrieval_results_list and i < len(retrieval_results_list):
                retrieval_results = retrieval_results_list[i]

            response = self.generate(question, context, retrieval_results)
            responses.append(response)

        return responses
