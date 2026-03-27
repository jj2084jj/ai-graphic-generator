import httpx
from typing import Optional
from app.config import get_settings

settings = get_settings()

REPLICATE_API_URL = "https://api.replicate.com/v1"


def _headers():
    return {
        "Authorization": f"Bearer {settings.replicate_api_token}",
        "Content-Type": "application/json",
    }


async def create_txt2img_prediction(
    prompt: str,
    negative_prompt: Optional[str] = None,
    width: int = 1024,
    height: int = 1024,
    num_inference_steps: int = 30,
    guidance_scale: float = 7.5,
    seed: Optional[int] = None,
    lora_url: Optional[str] = None,
    lora_scale: float = 0.8,
) -> dict:
    """Create a text-to-image prediction on Replicate using SDXL."""
    input_data = {
        "prompt": prompt,
        "width": width,
        "height": height,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
    }

    if negative_prompt:
        input_data["negative_prompt"] = negative_prompt
    if seed is not None:
        input_data["seed"] = seed
    if lora_url:
        input_data["replicate_weights"] = lora_url
        input_data["lora_scale"] = lora_scale

    payload = {
        "version": settings.replicate_sdxl_model.split(":")[-1],
        "input": input_data,
    }

    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{REPLICATE_API_URL}/predictions",
            headers=_headers(),
            json=payload,
            timeout=30.0,
        )
        response.raise_for_status()
        return response.json()


async def create_img2img_prediction(
    prompt: str,
    image_url: str,
    negative_prompt: Optional[str] = None,
    strength: float = 0.7,
    num_inference_steps: int = 30,
    guidance_scale: float = 7.5,
    lora_url: Optional[str] = None,
    lora_scale: float = 0.8,
) -> dict:
    """Create an image-to-image prediction on Replicate."""
    input_data = {
        "prompt": prompt,
        "image": image_url,
        "prompt_strength": strength,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
    }

    if negative_prompt:
        input_data["negative_prompt"] = negative_prompt
    if lora_url:
        input_data["replicate_weights"] = lora_url
        input_data["lora_scale"] = lora_scale

    payload = {
        "version": settings.replicate_sdxl_model.split(":")[-1],
        "input": input_data,
    }

    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{REPLICATE_API_URL}/predictions",
            headers=_headers(),
            json=payload,
            timeout=30.0,
        )
        response.raise_for_status()
        return response.json()


async def get_prediction(prediction_id: str) -> dict:
    """Get the status of a prediction."""
    async with httpx.AsyncClient() as client:
        response = await client.get(
            f"{REPLICATE_API_URL}/predictions/{prediction_id}",
            headers=_headers(),
            timeout=30.0,
        )
        response.raise_for_status()
        return response.json()


async def create_training(
    training_data_url: str,
    destination_model: str,
    num_train_epochs: int = 4000,
    learning_rate: float = 1e-4,
) -> dict:
    """Start a LoRA fine-tuning training on Replicate."""
    payload = {
        "destination": destination_model,
        "input": {
            "input_images": training_data_url,
            "max_train_steps": num_train_epochs,
            "learning_rate": learning_rate,
            "use_face_detection_instead": False,
        },
    }

    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{REPLICATE_API_URL}/models/ostris/flux-dev-lora-trainer/versions/d995297071a44dcb72244e6c19462111649ec86a9646c32df56daa7f14801944/trainings",
            headers=_headers(),
            json=payload,
            timeout=30.0,
        )
        response.raise_for_status()
        return response.json()


async def get_training(training_id: str) -> dict:
    """Get the status of a training."""
    async with httpx.AsyncClient() as client:
        response = await client.get(
            f"{REPLICATE_API_URL}/trainings/{training_id}",
            headers=_headers(),
            timeout=30.0,
        )
        response.raise_for_status()
        return response.json()
