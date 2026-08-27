"""CLI script to start the FastAPI server."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import uvicorn
from src.config import API_HOST, API_PORT

if __name__ == "__main__":
    print("=" * 60)
    print("  AI Payment Risk Analyzer — Starting Server")
    print(f"  Dashboard: http://localhost:{API_PORT}")
    print(f"  API Docs:  http://localhost:{API_PORT}/docs")
    print("=" * 60)
    uvicorn.run(
        "src.api.main:app",
        host=API_HOST,
        port=API_PORT,
        reload=True,
    )
