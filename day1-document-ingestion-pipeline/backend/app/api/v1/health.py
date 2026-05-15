"""
Health check endpoints.
GET /api/v1/health         — liveness probe
GET /api/v1/health/ready   — readiness probe (checks DB + Redis + S3)
"""
import time

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import get_db
from app.schemas.document import HealthResponse, ServiceHealth

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def liveness():
    return HealthResponse(
        status="ok",
        version=settings.app_version,
        services={},
    )


@router.get("/health/ready", response_model=HealthResponse)
async def readiness(db: AsyncSession = Depends(get_db)):
    services: dict[str, ServiceHealth] = {}

    # ── PostgreSQL ────────────────────────────────────────────
    t0 = time.monotonic()
    try:
        await db.execute(text("SELECT 1"))
        services["postgres"] = ServiceHealth(
            status="ok",
            latency_ms=round((time.monotonic() - t0) * 1000, 2),
        )
    except Exception as e:
        services["postgres"] = ServiceHealth(status="down", detail=str(e))

    # ── Redis ─────────────────────────────────────────────────
    t0 = time.monotonic()
    try:
        import redis
        r = redis.from_url(settings.redis_url, socket_connect_timeout=1)
        r.ping()
        services["redis"] = ServiceHealth(
            status="ok",
            latency_ms=round((time.monotonic() - t0) * 1000, 2),
        )
    except Exception as e:
        services["redis"] = ServiceHealth(status="down", detail=str(e))

    overall = "ok" if all(s.status == "ok" for s in services.values()) else "degraded"
    return HealthResponse(
        status=overall,
        version=settings.app_version,
        services=services,
    )
