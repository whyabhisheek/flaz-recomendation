from sqlalchemy import Column, Integer, String, Float, DateTime, Text, Boolean, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

Base = declarative_base()


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True)
    username = Column(String(50), unique=True, index=True)
    community_id = Column(Integer, index=True)
    block_id = Column(Integer, index=True)
    preferences = Column(Text)  # JSON string
    created_at = Column(DateTime, default=func.now())

    interactions = relationship("Interaction", back_populates="user")


class Item(Base):
    __tablename__ = "items"

    id = Column(Integer, primary_key=True)
    title = Column(String(200))
    content = Column(Text)
    category = Column(String(50), index=True)
    creator_id = Column(Integer, index=True)
    community_id = Column(Integer, index=True)
    block_id = Column(Integer, index=True)
    tags = Column(Text)  # JSON array as string
    quality_score = Column(Float, default=0.5)
    popularity_score = Column(Float, default=0.0)
    created_at = Column(DateTime, default=func.now())
    is_active = Column(Boolean, default=True)

    interactions = relationship("Interaction", back_populates="item")


class Interaction(Base):
    __tablename__ = "interactions"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True)
    item_id = Column(Integer, ForeignKey("items.id"), index=True)
    interaction_type = Column(String(20))  # view, like, share, comment
    rating = Column(Float, nullable=True)
    timestamp = Column(DateTime, default=func.now())

    user = relationship("User", back_populates="interactions")
    item = relationship("Item", back_populates="interactions")


class Feedback(Base):
    __tablename__ = "feedback"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, index=True)
    item_id = Column(Integer, index=True)
    feedback_type = Column(String(20))  # positive, negative, not_interested
    timestamp = Column(DateTime, default=func.now())