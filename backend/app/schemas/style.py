from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime


class StyleCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    description: Optional[str] = None
    prompt_prefix: str = ""
    prompt_suffix: str = ""
    lora_scale: str = "0.8"
    thumbnail_url: Optional[str] = None


class StyleUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    prompt_prefix: Optional[str] = None
    prompt_suffix: Optional[str] = None
    lora_scale: Optional[str] = None
    lora_model_url: Optional[str] = None
    thumbnail_url: Optional[str] = None
    is_active: Optional[bool] = None


class StyleResponse(BaseModel):
    id: str
    name: str
    description: Optional[str] = None
    prompt_prefix: str
    prompt_suffix: str
    lora_model_url: Optional[str] = None
    lora_scale: str
    thumbnail_url: Optional[str] = None
    is_active: bool
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class TrainingJobResponse(BaseModel):
    id: str
    style_id: str
    replicate_training_id: Optional[str] = None
    status: str
    model_url: Optional[str] = None
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True, "protected_namespaces": ()}
