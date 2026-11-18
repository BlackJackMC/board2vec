from __future__ import annotations

import os

from beanie import init_beanie
from pymongo import AsyncMongoClient
from pymongo.asynchronous.database import AsyncDatabase

from .models import DOCUMENT_MODELS

DEFAULT_DB_URL = "mongodb://board2vec_user:board2vec_password@localhost:27017/board2vec?authSource=board2vec"
DEFAULT_DB_NAME = "board2vec"


class DatabaseClient:
    def __init__(
        self,
        db_url: str | None = None,
        db_name: str | None = None,
    ) -> None:
        self.db_url = db_url or os.getenv("DB_URL", DEFAULT_DB_URL)
        self.db_name = db_name or os.getenv("DB_NAME", DEFAULT_DB_NAME)
        self._client: AsyncMongoClient | None = None
        self._database: AsyncDatabase | None = None

    @property
    def client(self) -> AsyncMongoClient:
        if self._client is None:
            raise RuntimeError("DatabaseClient is not connected. Call connect() first.")
        return self._client

    @property
    def database(self) -> AsyncDatabase:
        if self._database is None:
            raise RuntimeError("DatabaseClient is not connected. Call connect() first.")
        return self._database

    async def connect(self) -> DatabaseClient:
        if self._client is not None:
            return self

        self._client = AsyncMongoClient(self.db_url)
        self._database = self._client[self.db_name]
        await init_beanie(
            database=self._database,
            document_models=DOCUMENT_MODELS,
        )
        return self

    async def disconnect(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None
            self._database = None

    async def __aenter__(self) -> DatabaseClient:
        return await self.connect()

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.disconnect()


_default_client: DatabaseClient | None = None


async def init_db(
    db_url: str | None = None,
    db_name: str | None = None,
) -> DatabaseClient:
    global _default_client
    if _default_client is None:
        _default_client = DatabaseClient(db_url=db_url, db_name=db_name)
    await _default_client.connect()
    return _default_client


async def close_db() -> None:
    global _default_client
    if _default_client is not None:
        await _default_client.disconnect()
        _default_client = None
