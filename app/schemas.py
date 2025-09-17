from typing import List, Optional
from pydantic import BaseModel


class AskRequest(BaseModel):
    question: Optional[str] = None
    questions: Optional[List[str]] = None


class AskResponse(BaseModel):
    answer: str
    context: List[str]
    question: Optional[str] = None
    cached: Optional[bool] = False


class BatchAskResponse(BaseModel):
    results: List[AskResponse]