"""Style management and LoRA training service."""
import logging
from typing import Optional, List
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.models.style import Style
from app.models.training_job import TrainingJob
from app.services import replicate_service
from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


async def get_all_styles(db: AsyncSession) -> List[Style]:
    result = await db.execute(select(Style).order_by(Style.created_at.desc()))
    return list(result.scalars().all())


async def get_style(db: AsyncSession, style_id: str) -> Optional[Style]:
    result = await db.execute(select(Style).where(Style.id == style_id))
    return result.scalar_one_or_none()


async def create_style(
    db: AsyncSession,
    name: str,
    description: Optional[str] = None,
    prompt_prefix: str = "",
    prompt_suffix: str = "",
    lora_scale: str = "0.8",
    thumbnail_url: Optional[str] = None,
) -> Style:
    style = Style(
        name=name,
        description=description,
        prompt_prefix=prompt_prefix,
        prompt_suffix=prompt_suffix,
        lora_scale=lora_scale,
        thumbnail_url=thumbnail_url,
    )
    db.add(style)
    await db.flush()
    return style


async def update_style(db: AsyncSession, style_id: str, **kwargs) -> Optional[Style]:
    style = await get_style(db, style_id)
    if not style:
        return None

    for key, value in kwargs.items():
        if value is not None and hasattr(style, key):
            setattr(style, key, value)

    return style


async def delete_style(db: AsyncSession, style_id: str) -> bool:
    style = await get_style(db, style_id)
    if not style:
        return False
    await db.delete(style)
    return True


async def start_training(
    db: AsyncSession,
    style_id: str,
    training_data_path: str,
) -> Optional[TrainingJob]:
    """Start a LoRA training job."""
    style = await get_style(db, style_id)
    if not style:
        return None

    job = TrainingJob(
        style_id=style_id,
        training_data_path=training_data_path,
        status="starting",
    )
    db.add(job)
    await db.flush()

    try:
        if not settings.replicate_api_token:
            raise ValueError("No Replicate API token configured")

        # The training_data_path should be a publicly accessible URL to a ZIP file.
        # For local development, you'd need to upload to a public storage first.
        training_result = await replicate_service.create_training(
            training_data_url=training_data_path,
            destination_model=f"user/style-{style_id[:8]}",
            num_train_epochs=int(job.num_train_epochs),
            learning_rate=job.learning_rate,
        )
        job.replicate_training_id = training_result["id"]
        job.status = training_result.get("status", "starting")

    except Exception as e:
        logger.error(f"Failed to start training: {e}")
        job.status = "failed"
        job.error_message = str(e)

    return job


async def poll_training(db: AsyncSession, style_id: str) -> Optional[TrainingJob]:
    """Get the latest training job for a style and poll its status."""
    result = await db.execute(
        select(TrainingJob)
        .where(TrainingJob.style_id == style_id)
        .order_by(TrainingJob.created_at.desc())
    )
    job = result.scalar_one_or_none()

    if not job or not job.replicate_training_id:
        return job

    if job.status in ("succeeded", "failed", "canceled"):
        return job

    try:
        training_data = await replicate_service.get_training(job.replicate_training_id)
        job.status = training_data.get("status", job.status)
        job.logs = training_data.get("logs")

        if job.status == "succeeded":
            # Extract the trained model URL
            output = training_data.get("output", {})
            model_url = output.get("weights") or output.get("version")
            if model_url:
                job.model_url = model_url
                # Update the style with the new LoRA model
                style = await get_style(db, style_id)
                if style:
                    style.lora_model_url = model_url

        elif job.status == "failed":
            job.error_message = training_data.get("error", "Training failed")

    except Exception as e:
        logger.error(f"Failed to poll training {job.replicate_training_id}: {e}")

    return job
