from sqlalchemy import Column, String, Text, DateTime, Float, ForeignKey
from sqlalchemy.orm import relationship
from datetime import datetime, timezone
import uuid

from app.database import Base


class TrainingJob(Base):
    __tablename__ = "training_jobs"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    replicate_training_id = Column(String, nullable=True, index=True)

    # Status: "starting", "processing", "succeeded", "failed", "canceled"
    status = Column(String, nullable=False, default="starting")

    # Training config
    training_data_path = Column(String, nullable=True)  # Path to ZIP file
    num_train_epochs = Column(String, default="4000")
    learning_rate = Column(Float, default=1e-4)

    # Results
    model_url = Column(String, nullable=True)  # Trained LoRA model URL
    logs = Column(Text, nullable=True)
    error_message = Column(Text, nullable=True)

    # Style reference
    style_id = Column(String, ForeignKey("styles.id"), nullable=False)
    style = relationship("Style", back_populates="training_jobs")

    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))
