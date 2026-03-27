from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy.ext.asyncio import AsyncSession
from typing import Optional

from app.database import get_db
from app.schemas.transform import TransformResponse
from app.services import image_service, storage_service
from app.config import get_settings

router = APIRouter()
settings = get_settings()


@router.post("/transform", response_model=TransformResponse)
async def transform_image(
    file: UploadFile = File(...),
    prompt: str = Form(...),
    negative_prompt: Optional[str] = Form(None),
    style_id: Optional[str] = Form(None),
    strength: float = Form(0.7),
    num_inference_steps: int = Form(30),
    guidance_scale: float = Form(7.5),
    db: AsyncSession = Depends(get_db),
):
    """Upload an image and apply style transformation (img2img)."""
    # Validate file size
    content = await file.read()
    max_size = settings.max_upload_size_mb * 1024 * 1024
    if len(content) > max_size:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size is {settings.max_upload_size_mb}MB",
        )

    # Validate file type
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image files are allowed")

    # Save the source image
    source_path = storage_service.save_upload_file(
        content, file.filename or "upload.png", subfolder="images"
    )

    image = await image_service.create_transform(
        db=db,
        prompt=prompt,
        source_image_path=source_path,
        negative_prompt=negative_prompt,
        style_id=style_id,
        strength=strength,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
    )
    return image


@router.get("/transform/{image_id}", response_model=TransformResponse)
async def get_transform_status(image_id: str, db: AsyncSession = Depends(get_db)):
    """Poll the transformation status."""
    image = await image_service.poll_generation(db, image_id)
    if not image:
        raise HTTPException(status_code=404, detail="Transformation not found")
    if image.generation_type != "img2img":
        raise HTTPException(status_code=400, detail="Not a transformation")
    return image
