from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.schemas.generation import GenerateRequest, GenerateResponse
from app.services import image_service

router = APIRouter()


@router.post("/generate", response_model=GenerateResponse)
async def generate_image(request: GenerateRequest, db: AsyncSession = Depends(get_db)):
    """Start a text-to-image generation (async, returns prediction_id for polling)."""
    image = await image_service.create_generation(
        db=db,
        prompt=request.prompt,
        negative_prompt=request.negative_prompt,
        style_id=request.style_id,
        width=request.width,
        height=request.height,
        num_inference_steps=request.num_inference_steps,
        guidance_scale=request.guidance_scale,
        seed=request.seed,
    )
    return image


@router.get("/generate/{image_id}", response_model=GenerateResponse)
async def get_generation_status(image_id: str, db: AsyncSession = Depends(get_db)):
    """Poll the generation status. Returns image URL when complete."""
    image = await image_service.poll_generation(db, image_id)
    if not image:
        raise HTTPException(status_code=404, detail="Generation not found")
    return image
