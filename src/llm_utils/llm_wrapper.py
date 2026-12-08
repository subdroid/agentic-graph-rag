import asyncio
import httpx
import logging
import math
import os
from typing import List, Optional

logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)

DEFAULT_BASE_URL = "http://104.145.211.2:3000/v1/chat/completions"
DEFAULT_MODEL = "Qwen3-30B-synthesis"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 1024


from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

GCP_QWEN3_30B_API_KEY = os.getenv("GCP_QWEN3_30B_API_KEY")


async def generate_response(
    prompt: str,
    temperature: float = DEFAULT_TEMPERATURE,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> dict:
    headers = {
        "Authorization": f"Bearer {GCP_QWEN3_30B_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.post(base_url, headers=headers, json=payload, timeout=120)
            result = resp.json()
            if "choices" not in result:
                raise ValueError(f"API error: {result}")
            choice = result['choices'][0]
            content_ = choice['message']
            content = content_['content']
            reasoning = content_.get('reasoning_content')
            response = {"content": content, "reasoning": reasoning}
            return response
        except Exception as e:
            logger.error(f"Request failed: {e}")
            return ""



def main():
    query = "What is the capital of France?"
    response = asyncio.run(generate_response(query))
    print("Response:", response)

if __name__ == "__main__":
    main()