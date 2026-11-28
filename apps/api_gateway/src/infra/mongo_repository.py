from __future__ import annotations

import os
from typing import Any

DEFAULT_DB_URL = (
    "mongodb://board2vec_user:board2vec_password@localhost:27017/board2vec?authSource=board2vec"
)
DEFAULT_DB_NAME = "board2vec"
DEFAULT_COLLECTION_NAME = "boards"


class MongoBoardRecord:
    def __init__(
        self,
        collection: Any,
        *,
        board_id: str,
        status: str = "pending",
        result_url: str | None = None,
        filename: str = "",
        content_type: str = "",
        size_bytes: int = 0,
    ) -> None:
        self._collection = collection
        self._board_id = board_id
        self._status = status
        self._result_url = result_url
        self.filename = filename
        self.content_type = content_type
        self.size_bytes = size_bytes

    @property
    def status(self) -> str:
        return self._status

    @status.setter
    def status(self, value: str) -> None:
        self._status = value
        self._collection.update_one({"_id": self._board_id}, {"$set": {"status": value}})

    @property
    def result_url(self) -> str | None:
        return self._result_url

    @result_url.setter
    def result_url(self, value: str | None) -> None:
        self._result_url = value
        self._collection.update_one({"_id": self._board_id}, {"$set": {"result_url": value}})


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
    ) -> MongoBoardRecord:
        collection = self._get_collection()
        document = {
            "_id": board_id,
            "status": "pending",
            "result_url": None,
            "filename": filename,
            "content_type": content_type,
            "size_bytes": size_bytes,
        }
        collection.insert_one(document)
        return MongoBoardRecord(
            collection,
            board_id=board_id,
            status="pending",
            result_url=None,
            filename=filename,
            content_type=content_type,
            size_bytes=size_bytes,
        )

    def get(self, board_id: str) -> MongoBoardRecord | None:
        collection = self._get_collection()
        document = collection.find_one({"_id": board_id})
        if document is None:
            return None
        return MongoBoardRecord(
            collection,
            board_id=board_id,
            status=str(document.get("status", "pending")),
            result_url=document.get("result_url"),
            filename=str(document.get("filename", "")),
            content_type=str(document.get("content_type", "")),
            size_bytes=int(document.get("size_bytes", 0)),
        )

    def clear(self) -> None:
        self._get_collection().delete_many({})

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
            self._collection = None
