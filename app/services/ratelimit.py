import time
from fastapi import HTTPException, Request, status

from app.services.cache import Cache
from app.core.config import settings


class RateLimiter:
    @staticmethod
    async def check(request: Request, key_suffix: str = ""):
        client = await Cache.get_client()
        # Use IP + optional suffix (like username or route)
        ip = request.client.host if request.client else "unknown"
        key = f"rate:{ip}:{key_suffix}"
        # Increment counter with expiry window
        current = await client.incr(key)
        if current == 1:
            await client.expire(key, settings.RATE_LIMIT_WINDOW_SECONDS)
        if current > settings.RATE_LIMIT_REQUESTS:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="Rate limit exceeded")