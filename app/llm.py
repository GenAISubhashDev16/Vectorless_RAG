
import os

from openai import OpenAI
from dotenv import load_dotenv


# Load environment variables
load_dotenv()

# Get API key
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY is missing in .env")

# Create OpenAI client
client = OpenAI(api_key=api_key)


def generate_answer(question: str, context: str) -> str:
    """
    Generate an answer using retrieved document context.
    """

    if not context.strip():
        return "I could not find relevant information in the documents."

    prompt = f"""
    You are a helpful company policy assistant.

    Answer the user's question using ONLY the
    information provided in the context.

    If the answer is not available in the context,
    say that you do not have enough information.

    Context:
    {context}

    User Question:
    {question}

    Answer:
    """

    response = client.responses.create(
        model="gpt-4.1-mini",
        input=prompt
    )

    return response.output_text
