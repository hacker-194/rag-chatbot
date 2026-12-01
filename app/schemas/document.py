import datetime as dt
from enum import Enum

from pydantic import BaseModel, ConfigDict


class ChunkingStrategy(str, Enum):
    fixed_size = "fixed_size"
    recursive = "recursive"


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    file_type: str
    chunk_strategy: str
    chunk_size: int
    chunk_overlap: int
    chunk_count: int
    created_at: dt.datetime

