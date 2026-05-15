"""Celery application factory."""
from celery import Celery
from app.core.config import settings

celery_app = Celery(
    "doc_intelligence",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
    include=["app.workers.ingestion_tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,                 # Re-queue on worker crash
    worker_prefetch_multiplier=1,        # One task per worker at a time
    task_routes={
        "app.workers.ingestion_tasks.*": {"queue": "ingestion"},
    },
    task_soft_time_limit=300,            # 5 min soft limit
    task_time_limit=600,                 # 10 min hard limit
)
