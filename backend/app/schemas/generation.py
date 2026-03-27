from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)
    negative_prompt: Optional[str] = None
    style_id: Optional[str] = None
    width: int = Field(default=1024, ge=256, le=2048)
    height: int = Field(default=1024, ge=256, le=2048)
    num_inference_steps: int = Field(default=30, ge=1, le=100)
    guidance_scale: float = Field(default=7.5, ge=1.0, le=20.0)
    seed: Optional[int] = None


class GenerateResponse(BaseModel):
    id: str
    prediction_id: Optional[str] = None
    status: str
    prompt: str
    full_prompt: Optional[str] = None
    image_url: Optional[str] = None
    local_path: Optional[str] = None
    style_id: Optional[str] = None
    provider: str = "replicate"
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}
