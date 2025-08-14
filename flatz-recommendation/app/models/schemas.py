from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime

class RecommendationRequest(BaseModel):
    user_id: int
    limit: int = 10
    offset: int = 0

class RecommendationItem(BaseModel):
    item_id: int
    title: str
    category: str
    score: float
    reason: str

class RecommendationResponse(BaseModel):
    user_id: int
    items: List[RecommendationItem]
    timestamp: datetime

class FeedbackRequest(BaseModel):
    user_id: int
    item_id: int
    feedback_type: str  # positive, negative, not_interested

class FeedbackResponse(BaseModel):
    success: bool
    message: str