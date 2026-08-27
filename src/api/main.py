"""
FastAPI Application Entry Point.
Serves the API + frontend static files.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import API_TITLE, API_VERSION, FRONTEND_DIR
from src.api.routes import predict, explain, dashboard

# Create the FastAPI app
app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description="AI-powered fraud detection with explainable risk intelligence",
)

# CORS — allow frontend to call API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routes
app.include_router(predict.router, prefix="/api")
app.include_router(explain.router, prefix="/api")
app.include_router(dashboard.router, prefix="/api")


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    from src.config import GEMINI_API_KEY, MODEL_PATH
    return {
        "status": "healthy",
        "model_loaded": MODEL_PATH.exists(),
        "gemini_configured": bool(GEMINI_API_KEY),
    }


# Serve frontend static files
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    async def serve_frontend():
        """Serve the dashboard."""
        index_path = FRONTEND_DIR / "index.html"
        if index_path.exists():
            return FileResponse(str(index_path))
        return {"message": "Frontend not found. API is running at /docs"}
