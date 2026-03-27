"""Image generation orchestrator - coordinates between Replicate and OpenAI."""
import logging
from typing import Optional
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.models.image import Image
from app.models.style import Style
from app.services import replicate_service, openai_service, storage_service
from app.utils.prompt_templates import build_full_prompt
from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


async def create_generation(
    db: AsyncSession,
    prompt: str,
    negative_prompt: Optional[str] = None,
    style_id: Optional[str] = None,
    width: int = 1024,
    height: int = 1024,
    num_inference_steps: int = 30,
    guidance_scale: float = 7.5,
    seed: Optional[int] = None,
) -> Image:
    """Start a text-to-image generation."""
    # Build full prompt with style template
    style = None
    lora_url = None
    lora_scale = 0.8
    full_prompt = prompt

    if style_id:
        result = await db.execute(select(Style).where(Style.id == style_id))
        style = result.scalar_one_or_none()
        if style:
            full_prompt = build_full_prompt(prompt, style.prompt_prefix, style.prompt_suffix)
            lora_url = style.lora_model_url
            if style.lora_scale:
                lora_scale = float(style.lora_scale)

    # Create DB record
    image = Image(
        generation_type="txt2img",
        status="starting",
        prompt=prompt,
        negative_prompt=negative_prompt,
        full_prompt=full_prompt,
        width=width,
        height=height,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        seed=seed,
        style_id=style_id,
        provider="replicate",
    )
    db.add(image)
    await db.flush()

    # Try Replicate first
    try:
        if not settings.replicate_api_token:
            raise ValueError("No Replicate API token configured")

        prediction = await replicate_service.create_txt2img_prediction(
            prompt=full_prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
            lora_url=lora_url,
            lora_scale=lora_scale,
        )
        image.prediction_id = prediction["id"]
        image.status = prediction.get("status", "starting")

    except Exception as e:
        logger.warning(f"Replicate failed, trying OpenAI fallback: {e}")
        # Fallback to OpenAI DALL-E
        try:
            if not settings.openai_api_key:
                raise ValueError("No OpenAI API key configured")

            result = await openai_service.generate_image_dalle(
                prompt=full_prompt,
                size=_get_dalle_size(width, height),
            )
            image.provider = "openai"
            image.image_url = result["image_url"]
            image.status = "succeeded"

            # Save locally
            local_path = await storage_service.save_image_from_url(result["image_url"])
            image.local_path = local_path

        except Exception as fallback_error:
            logger.error(f"Both providers failed: {fallback_error}")
            image.status = "failed"
            image.error_message = f"Replicate: {e} | OpenAI: {fallback_error}"

    return image


async def poll_generation(db: AsyncSession, image_id: str) -> Optional[Image]:
    """Poll the status of a generation and update the DB record."""
    result = await db.execute(select(Image).where(Image.id == image_id))
    image = result.scalar_one_or_none()

    if not image:
        return None

    # If already completed or no prediction_id, return as-is
    if image.status in ("succeeded", "failed", "canceled") or not image.prediction_id:
        return image

    # Poll Replicate
    try:
        prediction = await replicate_service.get_prediction(image.prediction_id)
        image.status = prediction.get("status", image.status)

        if image.status == "succeeded":
            output = prediction.get("output")
            if output:
                image_url = output[0] if isinstance(output, list) else output
                image.image_url = image_url
                # Save locally
                local_path = await storage_service.save_image_from_url(image_url)
                image.local_path = local_path

        elif image.status == "failed":
            image.error_message = prediction.get("error", "Generation failed")

    except Exception as e:
        logger.error(f"Failed to poll prediction {image.prediction_id}: {e}")
        image.error_message = str(e)

    return image


async def create_transform(
    db: AsyncSession,
    prompt: str,
    source_image_path: str,
    negative_prompt: Optional[str] = None,
    style_id: Optional[str] = None,
    strength: float = 0.7,
    num_inference_steps: int = 30,
    guidance_scale: float = 7.5,
) -> Image:
    """Start an image-to-image transformation."""
    style = None
    lora_url = None
    lora_scale = 0.8
    full_prompt = prompt

    if style_id:
        result = await db.execute(select(Style).where(Style.id == style_id))
        style = result.scalar_one_or_none()
        if style:
            full_prompt = build_full_prompt(prompt, style.prompt_prefix, style.prompt_suffix)
            lora_url = style.lora_model_url
            if style.lora_scale:
                lora_scale = float(style.lora_scale)

    image = Image(
        generation_type="img2img",
        status="starting",
        prompt=prompt,
        negative_prompt=negative_prompt,
        full_prompt=full_prompt,
        strength=strength,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        source_image_path=source_image_path,
        style_id=style_id,
        provider="replicate",
    )
    db.add(image)
    await db.flush()

    try:
        if not settings.replicate_api_token:
            raise ValueError("No Replicate API token configured")

        # For img2img, we need to provide a publicly accessible URL for the source image.
        # In production, this would be a pre-signed URL or similar.
        # For local dev, we'll use a data URI or serve the file.
        source_url = f"http://backend:8000/{source_image_path}"

        prediction = await replicate_service.create_img2img_prediction(
            prompt=full_prompt,
            image_url=source_url,
            negative_prompt=negative_prompt,
            strength=strength,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            lora_url=lora_url,
            lora_scale=lora_scale,
        )
        image.prediction_id = prediction["id"]
        image.status = prediction.get("status", "starting")

    except Exception as e:
        logger.warning(f"Replicate img2img failed, trying OpenAI fallback: {e}")
        try:
            if not settings.openai_api_key:
                raise ValueError("No OpenAI API key configured")

            with open(source_image_path, "rb") as f:
                image_data = f.read()

            result = await openai_service.edit_image_dalle(
                prompt=full_prompt,
                image_data=image_data,
            )
            image.provider = "openai"
            image.image_url = result["image_url"]
            image.status = "succeeded"
            local_path = await storage_service.save_image_from_url(result["image_url"])
            image.local_path = local_path

        except Exception as fallback_error:
            logger.error(f"Both providers failed for img2img: {fallback_error}")
            image.status = "failed"
            image.error_message = f"Replicate: {e} | OpenAI: {fallback_error}"

    return image


def _get_dalle_size(width: int, height: int) -> str:
    """Map dimensions to DALL-E supported sizes."""
    if width == height:
        return "1024x1024"
    elif width > height:
        return "1792x1024"
    else:
        return "1024x1792"
