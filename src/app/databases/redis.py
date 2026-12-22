import redis
import redis.asyncio as aioredis

from app.config import settings

REDIS_HOST = settings.redis_host
REDIS_PORT = settings.redis_port

_raw_url = settings.redis_url

ASYNC_REDIS_URL = _raw_url

async_redis_client = aioredis.from_url(
    ASYNC_REDIS_URL,
    max_connections=10,
    decode_responses=True,
    socket_timeout=5.0,
    socket_connect_timeout=5.0,
)

SYNC_REDIS_URL = _raw_url

sync_redis_client = redis.Redis.from_url(
    SYNC_REDIS_URL,
    max_connections=10,
    decode_responses=True,
    socket_timeout=5.0,
    socket_connect_timeout=5.0,
)


# Dependency injection (e.g. FastAPI endpoints)
async def get_redis():
    """Async Redis client for FastAPI dependency."""
    yield async_redis_client


def get_sync_redis():
    """Synchronous Redis client for background tasks / Celery."""
    yield sync_redis_client
