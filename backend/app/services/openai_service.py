import httpx
from typing import Optional
from app.config import get_settings

settings = get_settings()


async def generate_image_dalle(
    prompt: str,
    size: str = "1024x1024",
    quality: str = "standard",
    n: int = 1,
) -> dict:
    """Generate an image using OpenAI DALL-E 3 as a fallback."""
    headers = {
        "Authorization": f"Bearer {settings.openai_api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": "dall-e-3",
        "prompt": prompt,
        "size": size,
        "quality": quality,
        "n": n,
    }

    async with httpx.AsyncClient() as client:
        response = await client.post(
            "https://api.openai.com/v1/images/generations",
            headers=headers,
            json=payload,
            timeout=120.0,
        )
        response.raise_for_status()
        data = response.json()

    return {
        "image_url": data["data"][0]["url"],
        "revised_prompt": data["data"][0].get("revised_prompt"),
    }


async def edit_image_dalle(
    prompt: str,
    image_data: bytes,
    size: str = "1024x1024",
) -> dict:
    """Edit an image using OpenAI DALL-E 2 (image editing)."""
    headers = {
        "Authorization": f"Bearer {settings.openai_api_key}",
    }

    async with httpx.AsyncClient() as client:
        response = await client.post(
            "https://api.openai.com/v1/images/edits",
            headers=headers,
            files={"image": ("image.png", image_data, "image/png")},
            data={"prompt": prompt, "size": size, "n": 1},
            timeout=120.0,
        )
        response.raise_for_status()
        data = response.json()

    return {
        "image_url": data["data"][0]["url"],
    }
