from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, or_
from typing import Optional
import os

from app.database import get_db
from app.models.image import Image
from app.models.style import Style
from app.schemas.gallery import GalleryResponse, GalleryItem
from app.services import storage_service

router = APIRouter()


@router.get("/gallery", response_model=GalleryResponse)
async def get_gallery(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    type: Optional[str] = Query(None, description="Filter by generation type: txt2img or img2img"),
    style_id: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    db: AsyncSession = Depends(get_db),
):
    """Get paginated gallery of generated images."""
    query = select(Image).where(Image.status == "succeeded")

    if type:
        query = query.where(Image.generation_type == type)
    if style_id:
        query = query.where(Image.style_id == style_id)
    if search:
        query = query.where(
            or_(
                Image.prompt.ilike(f"%{search}%"),
                Image.full_prompt.ilike(f"%{search}%"),
            )
        )

    # Count total
    count_query = select(func.count()).select_from(query.subquery())
    total_result = await db.execute(count_query)
    total = total_result.scalar() or 0

    # Paginate
    query = query.order_by(Image.created_at.desc())
    query = query.offset((page - 1) * page_size).limit(page_size)

    result = await db.execute(query)
    images = result.scalars().all()

    # Build gallery items with style names
    items = []
    for img in images:
        style_name = None
        if img.style_id:
            style_result = await db.execute(select(Style.name).where(Style.id == img.style_id))
            style_name = style_result.scalar_one_or_none()

        items.append(
            GalleryItem(
                id=img.id,
                generation_type=img.generation_type,
                status=img.status,
                prompt=img.prompt,
                image_url=img.image_url,
                local_path=img.local_path,
                style_id=img.style_id,
                style_name=style_name,
                width=img.width or 1024,
                height=img.height or 1024,
                provider=img.provider,
                created_at=img.created_at,
            )
        )

    total_pages = (total + page_size - 1) // page_size

    return GalleryResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@router.delete("/gallery/{image_id}")
async def delete_gallery_item(image_id: str, db: AsyncSession = Depends(get_db)):
    """Delete an image from the gallery."""
    result = await db.execute(select(Image).where(Image.id == image_id))
    image = result.scalar_one_or_none()

    if not image:
        raise HTTPException(status_code=404, detail="Image not found")

    # Delete local file
    if image.local_path:
        storage_service.delete_file(image.local_path)
    if image.source_image_path:
        storage_service.delete_file(image.source_image_path)

    await db.delete(image)
    return {"detail": "Image deleted"}


@router.get("/gallery/{image_id}/download")
async def download_image(image_id: str, db: AsyncSession = Depends(get_db)):
    """Download the original image file."""
    result = await db.execute(select(Image).where(Image.id == image_id))
    image = result.scalar_one_or_none()

    if not image:
        raise HTTPException(status_code=404, detail="Image not found")

    if not image.local_path or not os.path.exists(image.local_path):
        raise HTTPException(status_code=404, detail="Image file not found on disk")

    return FileResponse(
        image.local_path,
        media_type="image/png",
        filename=f"ai-graphic-{image.id[:8]}.png",
    )
