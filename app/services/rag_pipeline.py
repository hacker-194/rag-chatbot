from app.services.llm import Message, get_chat_response
from app.services.retrieval import retrieve_documents
from app.services.vector_store import SearchResult

SYSTEM_PROMPT = """You are an assistant that answers questions about uploaded documents.
Use only the document context below. Do not make up facts.
When you use a passage, cite its number like [1].
If the answer is not in the context, say that the uploaded documents do not contain the answer.
Keep the answer clear and direct.

Document context:
{context}
"""


def answer_question(
    history: list[Message], question: str
) -> tuple[str, list[SearchResult]]:
    # Adding recent questions helps with short follow-ups such as "what about the price?".
    previous_questions = [
        item["content"] for item in history if item.get("role") == "user"
    ][-2:]
    search_text = " ".join([*previous_questions, question])
    results = retrieve_documents(search_text)

    if not results:
        return "I could not find relevant information in the uploaded documents.", []

    context = "\n\n".join(
        f"[{index}] {result.text}" for index, result in enumerate(results, start=1)
    )
    messages: list[Message] = [
        {"role": "system", "content": SYSTEM_PROMPT.format(context=context)},
        *history,
        {"role": "user", "content": question},
    ]
    return get_chat_response(messages), results
