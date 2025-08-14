import os
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from app.models.database import Base, User, Item, Interaction


def setup_database():
    """Setup database and load initial data"""

    # Database connection
    DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://user:password@localhost/flatz_db")
    engine = create_engine(DATABASE_URL)

    # Create tables
    Base.metadata.drop_all(bind=engine)  # Drop existing tables
    Base.metadata.create_all(bind=engine)

    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = SessionLocal()

    try:
        # Load and insert users
        users_df = pd.read_csv("data/users.csv")
        for _, row in users_df.iterrows():
            user = User(
                id=row['id'],
                username=row['username'],
                community_id=row['community_id'],
                block_id=row['block_id'],
                preferences=row['preferences'],
                created_at=pd.to_datetime(row['created_at'])
            )
            session.add(user)

        # Load and insert items
        items_df = pd.read_csv("data/items.csv")
        for _, row in items_df.iterrows():
            item = Item(
                id=row['id'],
                title=row['title'],
                content=row['content'],
                category=row['category'],
                creator_id=row['creator_id'],
                community_id=row['community_id'],
                block_id=row['block_id'],
                tags=row['tags'],
                quality_score=row['quality_score'],
                popularity_score=row['popularity_score'],
                created_at=pd.to_datetime(row['created_at']),
                is_active=row['is_active']
            )
            session.add(item)

        # Load and insert interactions
        interactions_df = pd.read_csv("data/interactions.csv")
        for _, row in interactions_df.iterrows():
            interaction = Interaction(
                id=row['id'],
                user_id=row['user_id'],
                item_id=row['item_id'],
                interaction_type=row['interaction_type'],
                rating=row['rating'] if pd.notna(row['rating']) else None,
                timestamp=pd.to_datetime(row['timestamp'])
            )
            session.add(interaction)

        session.commit()
        print("Database setup completed successfully!")

    except Exception as e:
        session.rollback()
        print(f"Error setting up database: {e}")
    finally:
        session.close()


if __name__ == "__main__":
    setup_database()