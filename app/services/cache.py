import asyncio
from typing import Optional
import json

import redis.asyncio as redis

from app.core.config import settings
from app.metrics import CACHE_HITS, CACHE_MISSES


class Cache:
    _client: Optional[redis.Redis] = None

    @classmethod
    async def get_client(cls) -> redis.Redis:
        if cls._client is None:
            cls._client = redis.from_url(settings.REDIS_URL, decode_responses=True)
        return cls._client

    @classmethod
    async def get(cls, key: str) -> Optional[str]:
        client = await cls.get_client()
        return await client.get(key)

    @classmethod
    async def set(cls, key: str, value: str, ttl: Optional[int] = None):
        client = await cls.get_client()
        ttl_seconds = ttl if ttl is not None else settings.CACHE_TTL_SECONDS
        await client.set(key, value, ex=ttl_seconds)

    @classmethod
    async def get_json(cls, key: str):
        val = await cls.get(key)
        if val is None:
            CACHE_MISSES.labels(type="get_json").inc()
            return None
        CACHE_HITS.labels(type="get_json").inc()
        return json.loads(val)

    @classmethod
    async def set_json(cls, key: str, value, ttl: Optional[int] = None):
        await cls.set(key, json.dumps(value), ttl)