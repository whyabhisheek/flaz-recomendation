from typing import List, Dict, Tuple
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import json

from app.services.embeddings import EmbeddingService
from app.utils.safety import SafetyFilter


class RecommendationService:
    def __init__(self, db_session):
        self.db = db_session
        self.embedding_service = EmbeddingService()
        self.safety_filter = SafetyFilter()
        self.tfidf_vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.user_item_matrix = None
        self.item_embeddings = {}

    def generate_candidates(self, user_id: int, limit: int = 50) -> List[Dict]:
        """Generate candidate items using multiple strategies"""
        # Get user info
        user_query = "SELECT * FROM users WHERE id = %s"
        user_data = pd.read_sql(user_query, self.db.bind, params=[user_id])

        if user_data.empty:
            return self._cold_start_recommendations(limit)

        user = user_data.iloc[0]
        candidates = []

        # Strategy 1: Content-based filtering
        content_candidates = self._content_based_filtering(user_id, limit // 3)
        candidates.extend(content_candidates)

        # Strategy 2: Collaborative filtering
        collab_candidates = self._collaborative_filtering(user_id, limit // 3)
        candidates.extend(collab_candidates)

        # Strategy 3: Popularity/Recency based
        popularity_candidates = self._popularity_recency_filtering(
            user['community_id'], user['block_id'], limit // 3
        )
        candidates.extend(popularity_candidates)

        # Remove duplicates and apply safety filters
        seen_items = set()
        unique_candidates = []
        for item in candidates:
            if item['id'] not in seen_items:
                unique_candidates.append(item)
                seen_items.add(item['id'])

        # Apply safety filters
        filtered_candidates = self.safety_filter.filter_items(
            unique_candidates, user['community_id']
        )

        return filtered_candidates[:limit]

    def _content_based_filtering(self, user_id: int, limit: int) -> List[Dict]:
        """Content-based recommendations using embeddings"""
        # Get user's interaction history
        history_query = """
        SELECT i.*, it.title, it.content, it.category, it.tags
        FROM interactions i
        JOIN items it ON i.item_id = it.id
        WHERE i.user_id = %s AND i.interaction_type IN ('like', 'view')
        ORDER BY i.timestamp DESC
        LIMIT 20
        """
        user_history = pd.read_sql(history_query, self.db.bind, params=[user_id])

        if user_history.empty:
            return []

        # Create user profile from interaction history
        liked_content = []
        for _, row in user_history.iterrows():
            content = f"{row['title']} {row['content']} {row['category']}"
            liked_content.append(content)

        user_profile_text = " ".join(liked_content)
        user_embedding = self.embedding_service.get_text_embedding(user_profile_text)

        # Get candidate items (not already interacted with)
        candidates_query = """
        SELECT * FROM items 
        WHERE id NOT IN (
            SELECT item_id FROM interactions WHERE user_id = %s
        ) AND is_active = true
        ORDER BY created_at DESC
        LIMIT 200
        """
        candidates = pd.read_sql(candidates_query, self.db.bind, params=[user_id])

        # Calculate similarities
        recommendations = []
        for _, item in candidates.iterrows():
            item_text = f"{item['title']} {item['content']} {item['category']}"
            if item['id'] not in self.item_embeddings:
                self.item_embeddings[item['id']] = self.embedding_service.get_text_embedding(item_text)

            similarity = self.embedding_service.cosine_similarity(
                user_embedding, self.item_embeddings[item['id']]
            )

            recommendations.append({
                'id': item['id'],
                'title': item['title'],
                'category': item['category'],
                'creator_id': item['creator_id'],
                'community_id': item['community_id'],
                'quality_score': item['quality_score'],
                'score': similarity,
                'reason': f"Similar to your {item['category']} interests"
            })

        # Sort by similarity score
        recommendations.sort(key=lambda x: x['score'], reverse=True)
        return recommendations[:limit]

    def _collaborative_filtering(self, user_id: int, limit: int) -> List[Dict]:
        """Collaborative filtering recommendations"""
        # Get user-item interaction matrix
        interactions_query = """
        SELECT user_id, item_id, 
               CASE 
                   WHEN interaction_type = 'like' THEN 1.0
                   WHEN interaction_type = 'view' THEN 0.5
                   WHEN interaction_type = 'share' THEN 1.5
                   ELSE 0.5
               END as rating
        FROM interactions
        WHERE timestamp > NOW() - INTERVAL '30 days'
        """
        interactions_df = pd.read_sql(interactions_query, self.db.bind)

        if interactions_df.empty:
            return []

        # Create user-item matrix
        user_item_matrix = interactions_df.pivot_table(
            index='user_id',
            columns='item_id',
            values='rating',
            fill_value=0
        )

        if user_id not in user_item_matrix.index:
            return []

        # Find similar users
        user_similarities = cosine_similarity([user_item_matrix.loc[user_id]], user_item_matrix)
        similar_users = user_similarities[0].argsort()[-10:-1][::-1]  # Top 9 similar users

        # Get recommendations from similar users
        user_items = set(user_item_matrix.loc[user_id][user_item_matrix.loc[user_id] > 0].index)
        recommendations = defaultdict(float)

        for similar_user_idx in similar_users:
            similar_user_id = user_item_matrix.index[similar_user_idx]
            similarity_score = user_similarities[0][similar_user_idx]

            similar_user_items = user_item_matrix.loc[similar_user_id]
            for item_id, rating in similar_user_items.items():
                if rating > 0 and item_id not in user_items:
                    recommendations[item_id] += rating * similarity_score

        # Get item details and format recommendations
        if not recommendations:
            return []

        item_ids = list(recommendations.keys())[:limit * 2]  # Get more to filter later
        items_query = f"""
        SELECT * FROM items 
        WHERE id IN ({','.join(map(str, item_ids))}) AND is_active = true
        """
        items_df = pd.read_sql(items_query, self.db.bind)

        result = []
        for _, item in items_df.iterrows():
            result.append({
                'id': item['id'],
                'title': item['title'],
                'category': item['category'],
                'creator_id': item['creator_id'],
                'community_id': item['community_id'],
                'quality_score': item['quality_score'],
                'score': recommendations[item['id']],
                'reason': "People with similar interests liked this"
            })

        result.sort(key=lambda x: x['score'], reverse=True)
        return result[:limit]

    def _popularity_recency_filtering(self, community_id: int, block_id: int, limit: int) -> List[Dict]:
        """Popularity and recency based recommendations"""
        query = """
        WITH item_stats AS (
            SELECT 
                i.id,
                i.title,
                i.category,
                i.creator_id,
                i.community_id,
                i.quality_score,
                i.created_at,
                COUNT(CASE WHEN int.interaction_type = 'like' THEN 1 END) as likes,
                COUNT(CASE WHEN int.interaction_type = 'view' THEN 1 END) as views,
                COUNT(CASE WHEN int.interaction_type = 'share' THEN 1 END) as shares,
                COUNT(int.id) as total_interactions
            FROM items i
            LEFT JOIN interactions int ON i.id = int.item_id
            WHERE i.community_id = %s 
                AND i.is_active = true
                AND i.created_at > NOW() - INTERVAL '7 days'
            GROUP BY i.id, i.title, i.category, i.creator_id, i.community_id, i.quality_score, i.created_at
        )
        SELECT *,
               (likes * 2 + shares * 3 + views * 0.5) as popularity_score,
               EXTRACT(EPOCH FROM (NOW() - created_at)) / 3600 as hours_old
        FROM item_stats
        ORDER BY (popularity_score / GREATEST(hours_old / 24, 0.1)) DESC
        LIMIT %s
        """

        popular_items = pd.read_sql(query, self.db.bind, params=[community_id, limit * 2])

        recommendations = []
        for _, item in popular_items.iterrows():
            score = item['popularity_score'] / max(item['hours_old'] / 24, 0.1)

            # Bonus for same block
            if 'block_id' in item and item['block_id'] == block_id:
                score *= 1.2
                reason = "Trending in your block"
            else:
                reason = "Trending in your community"

            recommendations.append({
                'id': item['id'],
                'title': item['title'],
                'category': item['category'],
                'creator_id': item['creator_id'],
                'community_id': item['community_id'],
                'quality_score': item['quality_score'],
                'score': score,
                'reason': reason
            })

        return recommendations[:limit]

    def _cold_start_recommendations(self, limit: int) -> List[Dict]:
        """Recommendations for new users"""
        query = """
        SELECT i.*, 
               COUNT(int.id) as interaction_count
        FROM items i
        LEFT JOIN interactions int ON i.id = int.item_id
        WHERE i.is_active = true
            AND i.quality_score > 0.7
            AND i.created_at > NOW() - INTERVAL '3 days'
        GROUP BY i.id
        ORDER BY interaction_count DESC, i.created_at DESC
        LIMIT %s
        """

        items = pd.read_sql(query, self.db.bind, params=[limit])

        recommendations = []
        for _, item in items.iterrows():
            recommendations.append({
                'id': item['id'],
                'title': item['title'],
                'category': item['category'],
                'creator_id': item['creator_id'],
                'community_id': item['community_id'],
                'quality_score': item['quality_score'],
                'score': item['interaction_count'],
                'reason': "Popular among new residents"
            })

        return recommendations

    def rank_candidates(self, candidates: List[Dict], user_id: int) -> List[Dict]:
        """Rank candidates using a hybrid approach"""
        if not candidates:
            return []

        # Get user's recent feedback for learning
        feedback_query = """
        SELECT item_id, feedback_type FROM feedback 
        WHERE user_id = %s AND timestamp > NOW() - INTERVAL '7 days'
        """
        recent_feedback = pd.read_sql(feedback_query, self.db.bind, params=[user_id])

        # Calculate final scores
        for item in candidates:
            final_score = item['score']

            # Recency boost (more recent items get higher scores)
            final_score *= 1.1  # Base boost for all items

            # Quality score influence
            final_score *= (0.5 + item['quality_score'])

            # Apply feedback learning
            if not recent_feedback.empty:
                item_feedback = recent_feedback[recent_feedback['item_id'] == item['id']]
                if not item_feedback.empty:
                    feedback_type = item_feedback.iloc[0]['feedback_type']
                    if feedback_type == 'positive':
                        final_score *= 1.3
                    elif feedback_type == 'negative':
                        final_score *= 0.3
                    elif feedback_type == 'not_interested':
                        final_score *= 0.1

            item['final_score'] = final_score

        # Sort by final score
        candidates.sort(key=lambda x: x['final_score'], reverse=True)
        return candidates

    def log_feedback(self, user_id: int, item_id: int, feedback_type: str):
        """Log user feedback for future learning"""
        from app.models.database import Feedback

        feedback = Feedback(
            user_id=user_id,
            item_id=item_id,
            feedback_type=feedback_type
        )
        self.db.add(feedback)
        self.db.commit()