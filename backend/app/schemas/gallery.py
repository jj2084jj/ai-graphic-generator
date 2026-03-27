from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime


class GalleryItem(BaseModel):
    id: str
    generation_type: str
    status: str
    prompt: str
    image_url: Optional[str] = None
    local_path: Optional[str] = None
    style_id: Optional[str] = None
    style_name: Optional[str] = None
    width: int
    height: int
    provider: str
    created_at: datetime

    model_config = {"from_attributes": True}


class GalleryResponse(BaseModel):
    items: List[GalleryItem]
    total: int
    page: int
    page_size: int
    total_pages: int
