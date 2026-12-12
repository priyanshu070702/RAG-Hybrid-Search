import os
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from dotenv import load_dotenv

from config.settings import (
    GEMINI_MODEL,
    LLM_MAX_TOKENS,
    LLM_PROVIDER,
    OPENAI_MODEL,
)
from generation.prompt_builder import PromptMessages

load_dotenv()


@dataclass
class Answer:
    text: str
    citations: List[str]   # extracted citation strings from the answer text
    query: str
    chunks_used: int


def _generate_with_gemini(prompt: PromptMessages, model: str, max_tokens: int) -> str:
    """Call the Google GenAI SDK with system instruction and user prompt."""
    from google import genai
    from google.genai import types

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Missing GEMINI_API_KEY or GOOGLE_API_KEY in environment.")

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=prompt.user,
        config=types.GenerateContentConfig(
            system_instruction=prompt.system,
            max_output_tokens=max_tokens,
        ),
    )
    return response.text or ""


def _generate_with_openai(prompt: PromptMessages, model: str, max_tokens: int) -> str:
    """Call the OpenAI Chat Completions API with system and user messages."""
    from openai import OpenAI

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY in environment.")

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": prompt.system},
            {"role": "user", "content": prompt.user},
        ],
    )
    return response.choices[0].message.content or ""


_PROVIDERS: Dict[str, Tuple[str, Callable[[PromptMessages, str, int], str]]] = {
    "gemini": (GEMINI_MODEL, _generate_with_gemini),
    "openai": (OPENAI_MODEL, _generate_with_openai),
}


def generate(
    prompt: PromptMessages,
    query: str,
    chunks_used: int,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> Answer:
    """
    Generate a grounded answer using the configured LLM provider (Gemini or OpenAI),
    parse citation strings matching '[Source: ..., Section: ...]', and return an Answer.
    """
    selected_provider = (provider or LLM_PROVIDER).strip().lower()
    if selected_provider not in _PROVIDERS:
        supported = ", ".join(sorted(_PROVIDERS))
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{selected_provider}'. Choose from: {supported}"
        )

    default_model, generator_fn = _PROVIDERS[selected_provider]
    selected_model = model or default_model
    text = generator_fn(prompt, selected_model, LLM_MAX_TOKENS)
    citations = re.findall(r'\[Source: .+?, Section: .+?\]', text)

    return Answer(
        text=text,
        citations=citations,
        query=query,
        chunks_used=chunks_used,
    )
