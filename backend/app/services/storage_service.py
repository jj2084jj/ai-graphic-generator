import os
import uuid
import httpx
from app.config import get_settings

settings = get_settings()


async def save_image_from_url(image_url: str, subfolder: str = "images") -> str:
    """Download an image from a URL and save it locally. Returns the relative path."""
    ext = ".png"
    if ".jpg" in image_url or ".jpeg" in image_url:
        ext = ".jpg"
    elif ".webp" in image_url:
        ext = ".webp"

    filename = f"{uuid.uuid4()}{ext}"
    rel_path = os.path.join("uploads", subfolder, filename)
    abs_path = os.path.join(settings.upload_dir, subfolder, filename)

    os.makedirs(os.path.dirname(abs_path), exist_ok=True)

    async with httpx.AsyncClient() as client:
        response = await client.get(image_url, follow_redirects=True, timeout=60.0)
        response.raise_for_status()
        with open(abs_path, "wb") as f:
            f.write(response.content)

    return rel_path


def save_upload_file(file_content: bytes, filename: str, subfolder: str = "images") -> str:
    """Save uploaded file content. Returns the relative path."""
    ext = os.path.splitext(filename)[1] or ".png"
    new_filename = f"{uuid.uuid4()}{ext}"
    rel_path = os.path.join("uploads", subfolder, new_filename)
    abs_path = os.path.join(settings.upload_dir, subfolder, new_filename)

    os.makedirs(os.path.dirname(abs_path), exist_ok=True)

    with open(abs_path, "wb") as f:
        f.write(file_content)

    return rel_path


def delete_file(rel_path: str) -> bool:
    """Delete a file by its relative path."""
    abs_path = rel_path
    if not os.path.isabs(rel_path):
        # rel_path is like "uploads/images/xxx.png", resolve from project root
        abs_path = os.path.join(".", rel_path)

    if os.path.exists(abs_path):
        os.remove(abs_path)
        return True
    return False
