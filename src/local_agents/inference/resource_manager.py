import asyncio
from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

class ResourceManager:
    def __init__(self, generations: int = 1, embeddings: int = 1):
        self._generation = asyncio.Semaphore(generations)
        self._embedding = asyncio.Semaphore(embeddings)

    @asynccontextmanager
    async def generation_slot(self) -> AsyncIterator[None]:
        async with self._generation:
            yield

    @asynccontextmanager
    async def embedding_slot(self) -> AsyncIterator[None]:
        async with self._embedding:
            yield
