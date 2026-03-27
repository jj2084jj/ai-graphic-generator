from sqlalchemy import Column, String, Text, DateTime, Boolean
from sqlalchemy.orm import relationship
from datetime import datetime, timezone
import uuid

from app.database import Base


class Style(Base):
    __tablename__ = "styles"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String, nullable=False)
    description = Column(Text, nullable=True)

    # Prompt template system (TOSST-style)
    prompt_prefix = Column(Text, nullable=True, default="")
    prompt_suffix = Column(Text, nullable=True, default="")

    # LoRA model info
    lora_model_url = Column(String, nullable=True)
    lora_scale = Column(String, default="0.8")

    # Thumbnail
    thumbnail_url = Column(String, nullable=True)

    # Status
    is_active = Column(Boolean, default=True)

    # Relationships
    images = relationship("Image", back_populates="style")
    training_jobs = relationship("TrainingJob", back_populates="style")

    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))
