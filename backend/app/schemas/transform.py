from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


class TransformRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)
    negative_prompt: Optional[str] = None
    style_id: Optional[str] = None
    strength: float = Field(default=0.7, ge=0.0, le=1.0)
    num_inference_steps: int = Field(default=30, ge=1, le=100)
    guidance_scale: float = Field(default=7.5, ge=1.0, le=20.0)


class TransformResponse(BaseModel):
    id: str
    prediction_id: Optional[str] = None
    status: str
    prompt: str
    full_prompt: Optional[str] = None
    source_image_path: Optional[str] = None
    image_url: Optional[str] = None
    local_path: Optional[str] = None
    style_id: Optional[str] = None
    strength: Optional[float] = None
    provider: str = "replicate"
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}
