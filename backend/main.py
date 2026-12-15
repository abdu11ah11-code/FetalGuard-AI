"""FetalGuard AI API.

    uvicorn backend.main:app --reload          (run from the project root)

Docs at http://127.0.0.1:8000/docs. If frontend/dist exists (npm run build), the dashboard is
served from the same address, so a single command runs the whole demo.
"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend import database as db
from backend import services as svc
from backend.routes import analytics, assessments, predictions

DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"


@asynccontextmanager
async def lifespan(_app):
    db.init_db()
    svc.load_model()  # fail fast if models/ is missing
    yield


app = FastAPI(title="FetalGuard AI API", version="1.0.0", lifespan=lifespan,
              description="Fetal health classification from CTG features. " + svc.DISCLAIMER)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])

app.include_router(analytics.router)
app.include_router(predictions.router)
app.include_router(assessments.router)

if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = DIST / path
        if path and f.is_file():
            return FileResponse(f)
        return FileResponse(DIST / "index.html")
