"""FastAPI application factory for ChronoSelf."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from chronoself.api.routes import router
from chronoself.api.service import ChronoSelfService
from chronoself.config import ChronoSelfConfig


def create_app(config: ChronoSelfConfig | None = None) -> FastAPI:
    """Create configured FastAPI app sharing one ChronoSelfService instance."""
    app = FastAPI(
        title="ChronoSelf API",
        version="0.1.0",
        description="Self-Aware Temporal Deep Learning System for Human Behaviour Pattern Prediction",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.service = ChronoSelfService(config=config)
    app.include_router(router)

    dist_dir = app.state.service.config.project_root / "frontend" / "dist"
    has_ui = (dist_dir / "index.html").is_file()

    @app.get("/")
    def root():
        if has_ui:
            return RedirectResponse(url="/app/")
        return {
            "system": "ChronoSelf",
            "dashboard": "/app/",
            "docs": "/docs",
            "health": "/api/health",
        }

    if has_ui:
        app.mount("/app", StaticFiles(directory=str(dist_dir), html=True), name="frontend")

    return app


app = create_app()
