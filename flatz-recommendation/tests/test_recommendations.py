import pytest
import pandas as pd
from unittest.mock import Mock, MagicMock
from app.services.recommendation import RecommendationService
from app.services.embeddings import EmbeddingService
from app.utils.safety import SafetyFilter


class TestRecommendationService:

    @pytest.fixture
    def mock_db_session(self):
        """Mock database session"""
        session = Mock()
        session.bind = Mock()
        return session

    @pytest.fixture
    def recommendation_service(self, mock_db_session):
        """Create recommendation service with mocked dependencies"""
        service = RecommendationService(mock_db_session)
        service.embedding_service = Mock(spec=EmbeddingService)
        service.safety_filter = Mock(spec=SafetyFilter)
        return service

    def test_content_based_filtering(self, recommendation_service, mock_db_session):
        """Test content-based filtering"""
        # Mock user history
        history_data = pd.DataFrame([
            {'title': 'Community Event', 'content': 'Fun event', 'category': 'events'},
            {'title': 'Yoga Class', 'content': 'Relaxing yoga', 'category': 'events'}
        ])

        # Mock candidates
        candidates_data = pd.DataFrame([
            {'id': 1, 'title': 'Dance Class', 'content': 'Fun dance', 'category': 'events',
             'creator_id': 1, 'community_id': 1, 'quality_score': 0.8},
            {'id': 2, 'title': 'Book Club', 'content': 'Reading club', 'category': 'community',
             'creator_id': 2, 'community_id': 1, 'quality_score': 0.7}
        ])

        # Mock pandas read_sql calls
        pd.read_sql = Mock(side_effect=[history_data, candidates_data])

        # Mock embedding calculations
        recommendation_service.embedding_service.get_text_embedding.return_value = [0.1, 0.2, 0.3]
        recommendation_service.embedding_service.cosine_similarity.return_value = 0.8

        results = recommendation_service._content_based_filtering(user_id=1, limit=10)

        assert len(results) == 2
        assert all(item['score'] == 0.8 for item in results)
        assert all('reason' in item for item in results)

    def test_cold_start_recommendations(self, recommendation_service, mock_db_session):
        """Test cold start recommendations"""
        # Mock popular items for new users
        popular_items = pd.DataFrame([
            {'id': 1, 'title': 'Welcome Event', 'category': 'events',
             'creator_id': 1, 'community_id': 1, 'quality_score': 0.9,
             'interaction_count': 50},
            {'id': 2, 'title': 'Community Guide', 'category': 'community',
             'creator_id': 2, 'community_id': 1, 'quality_score': 0.8,
             'interaction_count': 30}
        ])

        pd.read_sql = Mock(return_value=popular_items)

        results = recommendation_service._cold_start_recommendations(limit=10)

        assert len(results) == 2
        assert all(item['reason'] == "Popular among new residents" for item in results)
        assert results[0]['score'] >= results[1]['score']  # Sorted by popularity

    def test_safety_filter(self):
        """Test safety and policy filters"""
        safety_filter = SafetyFilter()

        items = [
            {'id': 1, 'community_id': 1, 'creator_id': 1, 'quality_score': 0.8},
            {'id': 2, 'community_id': 2, 'creator_id': 1, 'quality_score': 0.9},  # Different community
            {'id': 3, 'community_id': 1, 'creator_id': 1, 'quality_score': 0.2},  # Low quality
            {'id': 4, 'community_id': 1, 'creator_id': 1, 'quality_score': 0.7},
            {'id': 5, 'community_id': 1, 'creator_id': 1, 'quality_score': 0.6},
            {'id': 6, 'community_id': 1, 'creator_id': 1, 'quality_score': 0.5},
            {'id': 7, 'community_id': 1, 'creator_id': 1, 'quality_score': 0.4},  # Should be filtered by frequency cap
        ]

        filtered = safety_filter.filter_items(items, user_community=1)

        # Should filter out different community, low quality, and excess from same creator
        assert len(filtered) <= 3  # Frequency cap
        assert all(item['community_id'] == 1 for item in filtered)  # Community isolation
        assert all(item['quality_score'] >= 0.3 for item in filtered)  # Quality filter

    def test_ranking_candidates(self, recommendation_service, mock_db_session):
        """Test candidate ranking"""
        candidates = [
            {'id': 1, 'score': 0.8, 'quality_score': 0.9, 'reason': 'Test 1'},
            {'id': 2, 'score': 0.6, 'quality_score': 0.7, 'reason': 'Test 2'},
            {'id': 3, 'score': 0.9, 'quality_score': 0.5, 'reason': 'Test 3'}
        ]

        # Mock no recent feedback
        pd.read_sql = Mock(return_value=pd.DataFrame())

        ranked = recommendation_service.rank_candidates(candidates, user_id=1)

        # Should be sorted by final_score (score * quality_score factor)
        assert len(ranked) == 3
        assert all('final_score' in item for item in ranked)
        assert ranked[0]['final_score'] >= ranked[1]['final_score'] >= ranked[2]['final_score']


class TestEmbeddingService:

    def test_cosine_similarity(self):
        """Test cosine similarity calculation"""
        service = EmbeddingService()

        # Test identical vectors
        vec1 = np.array([1, 0, 0])
        vec2 = np.array([1, 0, 0])
        similarity = service.cosine_similarity(vec1, vec2)
        assert abs(similarity - 1.0) < 1e-6

        # Test orthogonal vectors
        vec1 = np.array([1, 0, 0])
        vec2 = np.array([0, 1, 0])
        similarity = service.cosine_similarity(vec1, vec2)
        assert abs(similarity - 0.0) < 1e-6


if __name__ == "__main__":
    pytest.main([__file__])