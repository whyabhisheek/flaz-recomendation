import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import pickle
import os
from sqlalchemy import create_engine


def train_ranking_model():
    """Train a ranking model using historical interaction data"""

    DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://user:password@localhost/flatz_db")
    engine = create_engine(DATABASE_URL)

    # Load training data
    query = """
    SELECT 
        u.id as user_id,
        u.community_id as user_community,
        u.block_id as user_block,
        i.id as item_id,
        i.category,
        i.quality_score,
        i.popularity_score,
        i.community_id as item_community,
        i.block_id as item_block,
        EXTRACT(EPOCH FROM (NOW() - i.created_at)) / 3600 as item_age_hours,
        int.interaction_type,
        CASE 
            WHEN int.interaction_type = 'like' THEN 1.0
            WHEN int.interaction_type = 'share' THEN 1.5
            WHEN int.interaction_type = 'comment' THEN 1.2
            WHEN int.interaction_type = 'view' THEN 0.5
            ELSE 0.0
        END as target_score
    FROM interactions int
    JOIN users u ON int.user_id = u.id
    JOIN items i ON int.item_id = i.id
    WHERE int.timestamp > NOW() - INTERVAL '30 days'
    """

    df = pd.read_sql(query, engine)

    # Feature engineering
    df['community_match'] = (df['user_community'] == df['item_community']).astype(int)
    df['block_match'] = (df['user_block'] == df['item_block']).astype(int)
    df['recency_score'] = 1.0 / (1.0 + df['item_age_hours'] / 24.0)  # Decay over days

    # Category encoding (simple one-hot for this example)
    category_dummies = pd.get_dummies(df['category'], prefix='category')
    df = pd.concat([df, category_dummies], axis=1)

    # Select features
    feature_cols = [
                       'quality_score', 'popularity_score', 'community_match',
                       'block_match', 'recency_score'
                   ] + [col for col in df.columns if col.startswith('category_')]

    X = df[feature_cols]
    y = df['target_score']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    print(f"Model training completed. Test MSE: {mse:.4f}")

    # Save model
    os.makedirs("models", exist_ok=True)
    with open("models/ranking_model.pkl", "wb") as f:
        pickle.dump(model, f)

    # Save feature columns for inference
    with open("models/feature_columns.pkl", "wb") as f:
        pickle.dump(feature_cols, f)

    print("Model saved successfully!")


def precompute_embeddings():
    """Precompute embeddings for all items to speed up inference"""
    from app.services.embeddings import EmbeddingService

    DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://user:password@localhost/flatz_db")
    engine = create_engine(DATABASE_URL)

    embedding_service = EmbeddingService()

    # Load all items
    items_df = pd.read_sql("SELECT * FROM items WHERE is_active = true", engine)

    print(f"Precomputing embeddings for {len(items_df)} items...")

    for _, item in items_df.iterrows():
        item_text = f"{item['title']} {item['content']} {item['category']}"
        embedding = embedding_service.get_text_embedding(item_text)
        # Embedding is automatically cached in the service

    # Save embeddings cache
    os.makedirs("models", exist_ok=True)
    embedding_service.save_embeddings("models/item_embeddings.pkl")
    print("Embeddings precomputed and saved!")


if __name__ == "__main__":
    print("Starting model training...")
    train_ranking_model()
    precompute_embeddings()
    print("Training completed!")