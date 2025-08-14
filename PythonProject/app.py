# FlatZ AI Recommendation Service
# Complete implementation with FastAPI, PostgreSQL, and AI models

import asyncio
import json
import logging
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import uuid

import asyncpg
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestRegressor
import uvicorn

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Database Configuration
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://user:password@localhost:5432/flatz_reco")


# Models for API
class UserRequest(BaseModel):
    user_id: str
    limit: int = Field(default=10, ge=1, le=50)
    community_id: Optional[str] = None


class FeedbackRequest(BaseModel):
    user_id: str
    item_id: str
    action: str  # 'like', 'dislike', 'view', 'share', 'skip'
    timestamp: Optional[datetime] = None


class RecommendationItem(BaseModel):
    item_id: str
    title: str
    content_type: str
    creator_id: str
    community_id: str
    score: float
    reason: str
    created_at: datetime


class RecommendationResponse(BaseModel):
    user_id: str
    recommendations: List[RecommendationItem]
    generated_at: datetime


# Database Manager
class DatabaseManager:
    def __init__(self):
        self.pool = None

    async def initialize(self):
        """Initialize database connection pool"""
        self.pool = await asyncpg.create_pool(DATABASE_URL)
        await self.create_tables()
        logger.info("Database initialized successfully")

    async def create_tables(self):
        """Create necessary tables"""
        async with self.pool.acquire() as conn:
            # Users table
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    user_id VARCHAR(255) PRIMARY KEY,
                    username VARCHAR(255),
                    community_id VARCHAR(255),
                    block_id VARCHAR(255),
                    created_at TIMESTAMP DEFAULT NOW(),
                    preferences JSONB,
                    is_active BOOLEAN DEFAULT true
                )
            """)

            # Items table
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS items (
                    item_id VARCHAR(255) PRIMARY KEY,
                    title TEXT NOT NULL,
                    content TEXT,
                    content_type VARCHAR(100),
                    creator_id VARCHAR(255),
                    community_id VARCHAR(255),
                    created_at TIMESTAMP DEFAULT NOW(),
                    tags TEXT[],
                    quality_score FLOAT DEFAULT 1.0,
                    popularity_score FLOAT DEFAULT 0.0,
                    is_active BOOLEAN DEFAULT true
                )
            """)

            # Interactions table
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS interactions (
                    interaction_id SERIAL PRIMARY KEY,
                    user_id VARCHAR(255),
                    item_id VARCHAR(255),
                    action VARCHAR(50),
                    timestamp TIMESTAMP DEFAULT NOW(),
                    rating FLOAT,
                    FOREIGN KEY (user_id) REFERENCES users(user_id),
                    FOREIGN KEY (item_id) REFERENCES items(item_id)
                )
            """)

            # Embeddings table
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS embeddings (
                    item_id VARCHAR(255) PRIMARY KEY,
                    embedding FLOAT[],
                    model_version VARCHAR(50) DEFAULT 'v1',
                    created_at TIMESTAMP DEFAULT NOW(),
                    FOREIGN KEY (item_id) REFERENCES items(item_id)
                )
            """)

            # User profiles table for collaborative filtering
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS user_profiles (
                    user_id VARCHAR(255) PRIMARY KEY,
                    feature_vector FLOAT[],
                    updated_at TIMESTAMP DEFAULT NOW(),
                    FOREIGN KEY (user_id) REFERENCES users(user_id)
                )
            """)


# Content-Based Recommender
class ContentBasedRecommender:
    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.embeddings_cache = {}

    async def generate_embeddings(self):
        """Generate embeddings for all items"""
        async with self.db_manager.pool.acquire() as conn:
            items = await conn.fetch("""
                SELECT item_id, title, content, tags 
                FROM items 
                WHERE is_active = true
            """)

            if not items:
                return

            # Prepare text data
            texts = []
            item_ids = []
            for item in items:
                text = f"{item['title']} {item['content']} {' '.join(item['tags'] or [])}"
                texts.append(text)
                item_ids.append(item['item_id'])

            # Generate TF-IDF embeddings
            embeddings = self.vectorizer.fit_transform(texts).toarray()

            # Store embeddings in database
            for item_id, embedding in zip(item_ids, embeddings):
                await conn.execute("""
                    INSERT INTO embeddings (item_id, embedding) 
                    VALUES ($1, $2)
                    ON CONFLICT (item_id) 
                    DO UPDATE SET embedding = $2, created_at = NOW()
                """, item_id, embedding.tolist())

            logger.info(f"Generated embeddings for {len(item_ids)} items")

    async def get_content_candidates(self, user_id: str, limit: int = 20) -> List[Dict]:
        """Get content-based candidates for a user"""
        async with self.db_manager.pool.acquire() as conn:
            # Get user's interaction history
            user_items = await conn.fetch("""
                SELECT DISTINCT i.item_id, i.action, i.rating
                FROM interactions i
                WHERE i.user_id = $1 AND i.action IN ('like', 'view', 'share')
                ORDER BY i.timestamp DESC
                LIMIT 10
            """, user_id)

            if not user_items:
                return await self.get_popular_items(user_id, limit)

            # Get embeddings for user's liked items
            user_item_ids = [item['item_id'] for item in user_items]
            user_embeddings = await conn.fetch("""
                SELECT item_id, embedding FROM embeddings 
                WHERE item_id = ANY($1)
            """, user_item_ids)

            if not user_embeddings:
                return await self.get_popular_items(user_id, limit)

            # Calculate user profile as average of liked item embeddings
            user_vector = np.mean([np.array(emb['embedding']) for emb in user_embeddings], axis=0)

            # Get all item embeddings
            all_embeddings = await conn.fetch("""
                SELECT e.item_id, e.embedding, i.title, i.content_type, 
                       i.creator_id, i.community_id, i.created_at
                FROM embeddings e
                JOIN items i ON e.item_id = i.item_id
                WHERE i.is_active = true AND i.item_id NOT IN (
                    SELECT item_id FROM interactions 
                    WHERE user_id = $1 AND action IN ('like', 'view')
                )
            """, user_id)

            # Calculate similarities
            candidates = []
            for item in all_embeddings:
                similarity = cosine_similarity([user_vector], [np.array(item['embedding'])])[0][0]
                candidates.append({
                    'item_id': item['item_id'],
                    'title': item['title'],
                    'content_type': item['content_type'],
                    'creator_id': item['creator_id'],
                    'community_id': item['community_id'],
                    'created_at': item['created_at'],
                    'score': float(similarity),
                    'reason': f"Similar to your interests (similarity: {similarity:.2f})"
                })

            # Sort by similarity and return top candidates
            candidates.sort(key=lambda x: x['score'], reverse=True)
            return candidates[:limit]

    async def get_popular_items(self, user_id: str, limit: int) -> List[Dict]:
        """Get popular items for cold start users"""
        async with self.db_manager.pool.acquire() as conn:
            # Get user's community
            user_info = await conn.fetchrow("SELECT community_id FROM users WHERE user_id = $1", user_id)
            community_filter = ""
            params = [user_id, limit]

            if user_info and user_info['community_id']:
                community_filter = "AND i.community_id = $3"
                params.append(user_info['community_id'])

            popular_items = await conn.fetch(f"""
                SELECT i.item_id, i.title, i.content_type, i.creator_id, 
                       i.community_id, i.created_at, i.popularity_score
                FROM items i
                WHERE i.is_active = true 
                AND i.item_id NOT IN (
                    SELECT item_id FROM interactions 
                    WHERE user_id = $1 AND action IN ('like', 'view')
                )
                {community_filter}
                ORDER BY i.popularity_score DESC, i.created_at DESC
                LIMIT $2
            """, *params)

            return [{
                'item_id': item['item_id'],
                'title': item['title'],
                'content_type': item['content_type'],
                'creator_id': item['creator_id'],
                'community_id': item['community_id'],
                'created_at': item['created_at'],
                'score': float(item['popularity_score']),
                'reason': "Popular in your community"
            } for item in popular_items]


# Collaborative Filtering Recommender
class CollaborativeFilteringRecommender:
    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager
        self.svd_model = TruncatedSVD(n_components=50)
        self.user_item_matrix = None
        self.user_ids = []
        self.item_ids = []

    async def train_model(self):
        """Train collaborative filtering model"""
        async with self.db_manager.pool.acquire() as conn:
            # Get interaction data
            interactions = await conn.fetch("""
                SELECT user_id, item_id, 
                       CASE 
                           WHEN action = 'like' THEN 5
                           WHEN action = 'share' THEN 4
                           WHEN action = 'view' THEN 3
                           WHEN action = 'skip' THEN 1
                           WHEN action = 'dislike' THEN 0
                           ELSE 2
                       END as rating
                FROM interactions
                WHERE action IN ('like', 'dislike', 'view', 'share', 'skip')
            """)

            if len(interactions) < 10:
                logger.warning("Insufficient interaction data for collaborative filtering")
                return

            # Create user-item matrix
            df = pd.DataFrame(interactions)
            user_item_matrix = df.pivot_table(
                index='user_id',
                columns='item_id',
                values='rating',
                fill_value=0
            )

            self.user_ids = list(user_item_matrix.index)
            self.item_ids = list(user_item_matrix.columns)
            self.user_item_matrix = user_item_matrix.values

            # Train SVD model
            self.svd_model.fit(self.user_item_matrix)
            logger.info(
                f"Trained collaborative filtering model with {len(self.user_ids)} users and {len(self.item_ids)} items")

    async def get_collaborative_candidates(self, user_id: str, limit: int = 20) -> List[Dict]:
        """Get collaborative filtering candidates"""
        if self.user_item_matrix is None or user_id not in self.user_ids:
            return []

        async with self.db_manager.pool.acquire() as conn:
            user_idx = self.user_ids.index(user_id)

            # Get user's latent factors
            user_factors = self.svd_model.transform([self.user_item_matrix[user_idx]])

            # Compute item scores
            item_factors = self.svd_model.components_.T
            scores = np.dot(user_factors[0], item_factors.T)

            # Get top items user hasn't interacted with
            user_interacted = set(np.where(self.user_item_matrix[user_idx] > 0)[0])
            candidates = []

            for item_idx, score in enumerate(scores):
                if item_idx not in user_interacted and score > 0:
                    item_id = self.item_ids[item_idx]

                    # Get item details
                    item_info = await conn.fetchrow("""
                        SELECT title, content_type, creator_id, community_id, created_at
                        FROM items WHERE item_id = $1
                    """, item_id)

                    if item_info:
                        candidates.append({
                            'item_id': item_id,
                            'title': item_info['title'],
                            'content_type': item_info['content_type'],
                            'creator_id': item_info['creator_id'],
                            'community_id': item_info['community_id'],
                            'created_at': item_info['created_at'],
                            'score': float(score),
                            'reason': f"Users with similar taste also liked this (CF score: {score:.2f})"
                        })

            candidates.sort(key=lambda x: x['score'], reverse=True)
            return candidates[:limit]


# Popularity and Recency Recommender
class PopularityRecencyRecommender:
    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager

    async def get_popular_recent_candidates(self, user_id: str, limit: int = 20) -> List[Dict]:
        """Get popular and recent items from user's community"""
        async with self.db_manager.pool.acquire() as conn:
            # Get user's community and block
            user_info = await conn.fetchrow("""
                SELECT community_id, block_id FROM users WHERE user_id = $1
            """, user_id)

            if not user_info:
                return []

            # Get popular recent items from community/block
            recent_popular = await conn.fetch("""
                WITH item_stats AS (
                    SELECT 
                        i.item_id,
                        i.title,
                        i.content_type,
                        i.creator_id,
                        i.community_id,
                        i.created_at,
                        COUNT(int.interaction_id) as interaction_count,
                        AVG(CASE WHEN int.action = 'like' THEN 5 
                                 WHEN int.action = 'share' THEN 4
                                 WHEN int.action = 'view' THEN 3
                                 ELSE 2 END) as avg_rating,
                        EXTRACT(EPOCH FROM (NOW() - i.created_at))/86400.0 as days_old
                    FROM items i
                    LEFT JOIN interactions int ON i.item_id = int.item_id
                    WHERE i.is_active = true 
                    AND i.community_id = $2
                    AND i.created_at > NOW() - INTERVAL '7 days'
                    AND i.item_id NOT IN (
                        SELECT item_id FROM interactions 
                        WHERE user_id = $1 AND action IN ('like', 'view')
                    )
                    GROUP BY i.item_id, i.title, i.content_type, i.creator_id, i.community_id, i.created_at
                )
                SELECT *,
                       (interaction_count * 0.7 + COALESCE(avg_rating, 3) * 0.2 + (7 - LEAST(days_old, 7)) * 0.1) as combined_score
                FROM item_stats
                ORDER BY combined_score DESC, created_at DESC
                LIMIT $3
            """, user_id, user_info['community_id'], limit)

            return [{
                'item_id': item['item_id'],
                'title': item['title'],
                'content_type': item['content_type'],
                'creator_id': item['creator_id'],
                'community_id': item['community_id'],
                'created_at': item['created_at'],
                'score': float(item['combined_score']),
                'reason': f"Trending in your community (score: {item['combined_score']:.2f})"
            } for item in recent_popular]


# Learning to Rank Model
class RankingModel:
    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.is_trained = False

    def extract_features(self, user_id: str, candidates: List[Dict]) -> np.ndarray:
        """Extract ranking features"""
        features = []
        current_time = datetime.now()

        for candidate in candidates:
            # Time-based features
            time_diff = (current_time - candidate['created_at']).total_seconds() / 86400  # days
            recency_score = max(0, 1 - time_diff / 7)  # Decay over 7 days

            # Content features
            content_score = candidate.get('score', 0)

            # Community match (assuming user and item community match gets higher score)
            community_match = 1.0  # Simplified - could be enhanced

            # Creator diversity (simplified)
            creator_diversity = 0.5

            features.append([
                content_score,
                recency_score,
                community_match,
                creator_diversity,
                len(candidate['title']) / 100.0,  # Title length feature
            ])

        return np.array(features)

    async def train_model(self):
        """Train ranking model using historical data"""
        async with self.db_manager.pool.acquire() as conn:
            # Get training data from interactions
            training_data = await conn.fetch("""
                SELECT 
                    i.user_id,
                    i.item_id,
                    i.action,
                    i.timestamp,
                    it.title,
                    it.content_type,
                    it.creator_id,
                    it.community_id,
                    it.created_at,
                    CASE 
                        WHEN i.action = 'like' THEN 5
                        WHEN i.action = 'share' THEN 4
                        WHEN i.action = 'view' THEN 3
                        WHEN i.action = 'skip' THEN 1
                        WHEN i.action = 'dislike' THEN 0
                        ELSE 2
                    END as target
                FROM interactions i
                JOIN items it ON i.item_id = it.item_id
                WHERE i.timestamp > NOW() - INTERVAL '30 days'
                ORDER BY i.timestamp DESC
                LIMIT 10000
            """)

            if len(training_data) < 50:
                logger.warning("Insufficient training data for ranking model")
                return

            # Prepare features and targets
            X = []
            y = []

            for interaction in training_data:
                # Mock candidate data for feature extraction
                candidate = {
                    'item_id': interaction['item_id'],
                    'title': interaction['title'],
                    'content_type': interaction['content_type'],
                    'creator_id': interaction['creator_id'],
                    'community_id': interaction['community_id'],
                    'created_at': interaction['created_at'],
                    'score': 0.5  # Mock score
                }

                features = self.extract_features(interaction['user_id'], [candidate])[0]
                X.append(features)
                y.append(interaction['target'])

            if len(X) > 0:
                self.model.fit(X, y)
                self.is_trained = True
                logger.info(f"Trained ranking model with {len(X)} samples")

    def rank_candidates(self, user_id: str, candidates: List[Dict]) -> List[Dict]:
        """Rank candidates using learned model"""
        if not candidates:
            return candidates

        if self.is_trained:
            features = self.extract_features(user_id, candidates)
            predictions = self.model.predict(features)

            # Update scores with predictions
            for i, candidate in enumerate(candidates):
                candidate['score'] = float(predictions[i])

        # Sort by score
        candidates.sort(key=lambda x: x['score'], reverse=True)
        return candidates


# Policy and Safety Layer
class PolicySafetyLayer:
    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager
        self.creator_frequency_cap = 2  # Max items per creator in recommendations
        self.quality_threshold = 0.3

    async def apply_policies(self, user_id: str, candidates: List[Dict]) -> List[Dict]:
        """Apply safety and policy filters"""
        if not candidates:
            return candidates

        async with self.db_manager.pool.acquire() as conn:
            # Get user's community for isolation
            user_info = await conn.fetchrow("SELECT community_id FROM users WHERE user_id = $1", user_id)
            user_community = user_info['community_id'] if user_info else None

            # Apply filters
            filtered_candidates = []
            creator_count = {}

            for candidate in candidates:
                # Community isolation
                if user_community and candidate['community_id'] != user_community:
                    continue

                # Quality filter
                if candidate['score'] < self.quality_threshold:
                    continue

                # Creator frequency cap
                creator_id = candidate['creator_id']
                if creator_count.get(creator_id, 0) >= self.creator_frequency_cap:
                    continue

                creator_count[creator_id] = creator_count.get(creator_id, 0) + 1
                filtered_candidates.append(candidate)

            logger.info(f"Filtered {len(candidates)} candidates to {len(filtered_candidates)}")
            return filtered_candidates


# Main Recommendation Service
class RecommendationService:
    def __init__(self):
        self.db_manager = DatabaseManager()
        self.content_recommender = ContentBasedRecommender(self.db_manager)
        self.collaborative_recommender = CollaborativeFilteringRecommender(self.db_manager)
        self.popularity_recommender = PopularityRecencyRecommender(self.db_manager)
        self.ranking_model = RankingModel(self.db_manager)
        self.policy_layer = PolicySafetyLayer(self.db_manager)

    async def initialize(self):
        """Initialize all components"""
        await self.db_manager.initialize()
        await self.content_recommender.generate_embeddings()
        await self.collaborative_recommender.train_model()
        await self.ranking_model.train_model()
        logger.info("Recommendation service initialized")

    async def get_recommendations(self, user_id: str, limit: int = 10, community_id: Optional[str] = None) -> List[
        Dict]:
        """Get personalized recommendations for a user"""
        try:
            # Generate candidates from different sources
            content_candidates = await self.content_recommender.get_content_candidates(user_id, limit * 2)
            collaborative_candidates = await self.collaborative_recommender.get_collaborative_candidates(user_id, limit)
            popularity_candidates = await self.popularity_recommender.get_popular_recent_candidates(user_id, limit)

            # Combine and deduplicate candidates
            all_candidates = {}

            # Weight different sources
            for candidate in content_candidates:
                candidate['score'] *= 0.4  # Content weight
                all_candidates[candidate['item_id']] = candidate

            for candidate in collaborative_candidates:
                if candidate['item_id'] in all_candidates:
                    all_candidates[candidate['item_id']]['score'] += candidate['score'] * 0.3
                else:
                    candidate['score'] *= 0.3  # Collaborative weight
                    all_candidates[candidate['item_id']] = candidate

            for candidate in popularity_candidates:
                if candidate['item_id'] in all_candidates:
                    all_candidates[candidate['item_id']]['score'] += candidate['score'] * 0.3
                else:
                    candidate['score'] *= 0.3  # Popularity weight
                    all_candidates[candidate['item_id']] = candidate

            candidates_list = list(all_candidates.values())

            # Rank candidates
            ranked_candidates = self.ranking_model.rank_candidates(user_id, candidates_list)

            # Apply policies and safety filters
            safe_candidates = await self.policy_layer.apply_policies(user_id, ranked_candidates)

            # Return top recommendations
            return safe_candidates[:limit]

        except Exception as e:
            logger.error(f"Error getting recommendations for user {user_id}: {e}")
            return []

    async def record_feedback(self, user_id: str, item_id: str, action: str, timestamp: Optional[datetime] = None):
        """Record user feedback"""
        if timestamp is None:
            timestamp = datetime.now()

        try:
            async with self.db_manager.pool.acquire() as conn:
                await conn.execute("""
                    INSERT INTO interactions (user_id, item_id, action, timestamp)
                    VALUES ($1, $2, $3, $4)
                """, user_id, item_id, action, timestamp)

                # Update item popularity score
                await conn.execute("""
                    UPDATE items 
                    SET popularity_score = popularity_score + CASE 
                        WHEN $3 = 'like' THEN 1.0
                        WHEN $3 = 'share' THEN 2.0
                        WHEN $3 = 'view' THEN 0.1
                        WHEN $3 = 'dislike' THEN -0.5
                        ELSE 0
                    END
                    WHERE item_id = $2
                """, user_id, item_id, action)

                logger.info(f"Recorded feedback: {user_id} -> {action} -> {item_id}")

        except Exception as e:
            logger.error(f"Error recording feedback: {e}")
            raise


# FastAPI Application
app = FastAPI(title="FlatZ Recommendation Service", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global service instance
recommendation_service = None


@app.on_event("startup")
async def startup_event():
    global recommendation_service
    recommendation_service = RecommendationService()
    await recommendation_service.initialize()


@app.get("/")
async def root():
    return {"message": "FlatZ Recommendation Service", "version": "1.0.0"}


@app.get("/v1/reco/homefeed", response_model=RecommendationResponse)
async def get_homefeed(user_id: str, limit: int = 10, community_id: Optional[str] = None):
    """Get personalized home feed recommendations"""
    if not recommendation_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    if limit > 50:
        limit = 50

    try:
        candidates = await recommendation_service.get_recommendations(user_id, limit, community_id)

        recommendations = [
            RecommendationItem(
                item_id=candidate['item_id'],
                title=candidate['title'],
                content_type=candidate['content_type'],
                creator_id=candidate['creator_id'],
                community_id=candidate['community_id'],
                score=candidate['score'],
                reason=candidate['reason'],
                created_at=candidate['created_at']
            )
            for candidate in candidates
        ]

        return RecommendationResponse(
            user_id=user_id,
            recommendations=recommendations,
            generated_at=datetime.now()
        )

    except Exception as e:
        logger.error(f"Error in get_homefeed: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/v1/reco/feedback")
async def record_feedback(feedback: FeedbackRequest):
    """Record user feedback on recommendations"""
    if not recommendation_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    valid_actions = ['like', 'dislike', 'view', 'share', 'skip']
    if feedback.action not in valid_actions:
        raise HTTPException(status_code=400, detail=f"Invalid action. Must be one of: {valid_actions}")

    try:
        await recommendation_service.record_feedback(
            feedback.user_id,
            feedback.item_id,
            feedback.action,
            feedback.timestamp
        )
        return {"message": "Feedback recorded successfully"}

    except Exception as e:
        logger.error(f"Error recording feedback: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.get("/v1/reco/explanations")
async def get_explanations(user_id: str, item_id: str):
    """Get explanation for why an item was recommended"""
    if not recommendation_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    # This is a simplified explanation endpoint
    return {
        "user_id": user_id,
        "item_id": item_id,
        "explanation": "This item was recommended based on your interaction history and similar users' preferences."
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "timestamp": datetime.now()}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)