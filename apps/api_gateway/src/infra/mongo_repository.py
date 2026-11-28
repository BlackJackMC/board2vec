from __future__ import annotations

import os
from typing import Any

from app.ports.board_repository import BoardRecordPort
from infra.memory_repository import BoardRecord

DEFAULT_DB_URL = (
    "mongodb://board2vec_user:board2vec_password@localhost:27017/board2vec?authSource=board2vec"
)
DEFAULT_DB_NAME = "board2vec"
DEFAULT_COLLECTION_NAME = "boards"


class MongoBoardRepository:
    def __init__(
        self,
        db_url: str | None = None,
        *,
        db_name: str | None = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        collection: Any = None,
    ) -> None:
        self._db_url = db_url or os.getenv("DB_URL", DEFAULT_DB_URL)
        self._db_name = db_name or os.getenv("DB_NAME", DEFAULT_DB_NAME)
        self._collection_name = collection_name
        self._client: Any = None
        self._collection: Any = collection

    def _get_collection(self) -> Any:
        if self._collection is None:
            from pymongo import MongoClient

            self._client = MongoClient(self._db_url)
            self._collection = self._client[self._db_name][self._collection_name]
        return self._collection

    def create(
        self, board_id: str, filename: str, content_type: str, size_bytes: int
    ) -> BoardRecord:
        record = BoardRecord(
            filename=filename,
            content_type=content_type,
            size_bytes=size_bytes,
        )
        self._get_collection().insert_one(
            {
                "_id": board_id,
                "status": record.status,
                "result_url": record.result_url,
                "filename": record.filename,
                "content_type": record.content_type,
                "size_bytes": record.size_bytes,
                "polygon": record.polygon,
            }
        )
        return record

    def get(self, board_id: str) -> BoardRecord | None:
        document = self._get_collection().find_one({"_id": board_id})
        if document is None:
            return None
        return BoardRecord(
            status=str(document.get("status", "pending")),
            result_url=document.get("result_url"),
            filename=str(document.get("filename", "")),
            content_type=str(document.get("content_type", "")),
            size_bytes=int(document.get("size_bytes", 0)),
            polygon=document.get("polygon"),
        )

    def save(self, board_id: str, record: BoardRecordPort) -> None:
        self._get_collection().update_one(
            {"_id": board_id},
            {
                "$set": {
                    "status": record.status,
                    "result_url": record.result_url,
                    "polygon": record.polygon,
                }
            },
        )

    def clear(self) -> None:
        self._get_collection().delete_many({})

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
            self._collection = None
