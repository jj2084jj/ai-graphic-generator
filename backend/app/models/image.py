from sqlalchemy import Column, String, Integer, Float, DateTime, Text, ForeignKey
from sqlalchemy.orm import relationship
from datetime import datetime, timezone
import uuid

from app.database import Base


class Image(Base):
    __tablename__ = "images"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    prediction_id = Column(String, nullable=True, index=True)

    # Generation type: "txt2img" or "img2img"
    generation_type = Column(String, nullable=False, default="txt2img")

    # Status: "starting", "processing", "succeeded", "failed", "canceled"
    status = Column(String, nullable=False, default="starting")

    # Prompt info
    prompt = Column(Text, nullable=False)
    negative_prompt = Column(Text, nullable=True)
    full_prompt = Column(Text, nullable=True)

    # Generation params
    width = Column(Integer, default=1024)
    height = Column(Integer, default=1024)
    num_inference_steps = Column(Integer, default=30)
    guidance_scale = Column(Float, default=7.5)
    strength = Column(Float, nullable=True)  # For img2img
    seed = Column(Integer, nullable=True)

    # Results
    image_url = Column(String, nullable=True)  # Remote URL from Replicate
    local_path = Column(String, nullable=True)  # Local saved path
    source_image_path = Column(String, nullable=True)  # For img2img input

    # Style reference
    style_id = Column(String, ForeignKey("styles.id"), nullable=True)
    style = relationship("Style", back_populates="images")

    # Provider: "replicate" or "openai"
    provider = Column(String, default="replicate")

    # Metadata
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))
