from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os

from app.config import get_settings
from app.database import init_db
from app.routers import generation, transform, gallery, styles

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    os.makedirs(os.path.join(settings.upload_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(settings.upload_dir, "training"), exist_ok=True)
    yield


app = FastAPI(
    title=settings.app_name,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://frontend:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve uploaded files
os.makedirs(settings.upload_dir, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=settings.upload_dir), name="uploads")

# Include routers
app.include_router(generation.router, prefix="/api", tags=["generation"])
app.include_router(transform.router, prefix="/api", tags=["transform"])
app.include_router(gallery.router, prefix="/api", tags=["gallery"])
app.include_router(styles.router, prefix="/api", tags=["styles"])


@app.get("/api/health")
async def health_check():
    return {"status": "ok", "app": settings.app_name}
