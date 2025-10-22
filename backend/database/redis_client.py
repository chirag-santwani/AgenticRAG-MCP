import redis
from typing import Optional
from backend.config.settings import settings


class RedisClient:
    """Redis client for connecting to Redis via MCP Server."""

    def __init__(self):
        self._client: Optional[redis.Redis] = None

    def connect(self) -> redis.Redis:
        """Establish connection to Redis."""
        if self._client is None:
            self._client = redis.Redis(
                host=settings.redis_host,
                port=settings.redis_port,
                password=settings.redis_password,
                db=settings.redis_db,
                decode_responses=True,
            )
        return self._client

    def get_client(self) -> redis.Redis:
        """Get the Redis client instance."""
        if self._client is None:
            return self.connect()
        return self._client

    def close(self):
        """Close the Redis connection."""
        if self._client:
            self._client.close()
            self._client = None

    def ping(self) -> bool:
        """Check if Redis is connected."""
        try:
            return self.get_client().ping()
        except Exception:
            return False


# Global Redis client instance
redis_client = RedisClient()
