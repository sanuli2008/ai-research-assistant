"""
llm.py - Talk to the language model (Groq free tier).

Kept in its own file so you could swap Groq for another provider
(Gemini, a local Ollama model, ...) by changing only this file.
"""
from app import config


class LLMError(Exception):
    pass


def generate(system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
    """
    Send a prompt to the LLM and return its text reply.
    Low temperature = more factual, less creative answers.
    """
    if not config.GROQ_API_KEY:
        raise LLMError("GROQ_API_KEY is missing. Add it to your .env file.")

    from groq import Groq  # imported here so tests can run without a key

    client = Groq(api_key=config.GROQ_API_KEY)
    try:
        response = client.chat.completions.create(
            model=config.GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
        )
    except Exception as exc:  # rate limit, wrong model name, no internet...
        raise LLMError(f"LLM request failed: {exc}") from exc

    return response.choices[0].message.content.strip()
