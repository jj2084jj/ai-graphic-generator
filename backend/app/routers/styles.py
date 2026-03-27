from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from sqlalchemy.ext.asyncio import AsyncSession
from typing import List

from app.database import get_db
from app.schemas.style import StyleCreate, StyleUpdate, StyleResponse, TrainingJobResponse
from app.services import style_service, storage_service

router = APIRouter()


@router.get("/styles", response_model=List[StyleResponse])
async def list_styles(db: AsyncSession = Depends(get_db)):
    """Get all styles."""
    return await style_service.get_all_styles(db)


@router.post("/styles", response_model=StyleResponse)
async def create_style(data: StyleCreate, db: AsyncSession = Depends(get_db)):
    """Create a new style."""
    style = await style_service.create_style(
        db=db,
        name=data.name,
        description=data.description,
        prompt_prefix=data.prompt_prefix,
        prompt_suffix=data.prompt_suffix,
        lora_scale=data.lora_scale,
        thumbnail_url=data.thumbnail_url,
    )
    return style


@router.put("/styles/{style_id}", response_model=StyleResponse)
async def update_style(
    style_id: str, data: StyleUpdate, db: AsyncSession = Depends(get_db)
):
    """Update a style."""
    update_data = data.model_dump(exclude_unset=True)
    style = await style_service.update_style(db, style_id, **update_data)
    if not style:
        raise HTTPException(status_code=404, detail="Style not found")
    return style


@router.delete("/styles/{style_id}")
async def delete_style(style_id: str, db: AsyncSession = Depends(get_db)):
    """Delete a style."""
    deleted = await style_service.delete_style(db, style_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Style not found")
    return {"detail": "Style deleted"}


@router.post("/styles/{style_id}/train", response_model=TrainingJobResponse)
async def start_training(
    style_id: str,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
):
    """Start LoRA training for a style. Upload a ZIP file of training images."""
    if not file.filename or not file.filename.endswith(".zip"):
        raise HTTPException(status_code=400, detail="Please upload a ZIP file")

    content = await file.read()
    training_path = storage_service.save_upload_file(
        content, file.filename, subfolder="training"
    )

    job = await style_service.start_training(db, style_id, training_path)
    if not job:
        raise HTTPException(status_code=404, detail="Style not found")
    return job


@router.get("/styles/{style_id}/training-status", response_model=TrainingJobResponse)
async def get_training_status(style_id: str, db: AsyncSession = Depends(get_db)):
    """Get the latest training job status for a style."""
    job = await style_service.poll_training(db, style_id)
    if not job:
        raise HTTPException(status_code=404, detail="No training job found for this style")
    return job
