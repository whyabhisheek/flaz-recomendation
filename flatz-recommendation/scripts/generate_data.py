import pandas as pd
import numpy as np
import json
from datetime import datetime, timedelta
import random

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)


def generate_test_data():
    """Generate realistic test data for the recommendation system"""

    # Generate Users
    communities = range(1, 6)  # 5 communities
    blocks = range(1, 21)  # 20 blocks

    users_data = []
    for i in range(1, 1001):  # 1000 users
        community_id = random.choice(communities)
        block_id = random.choice(blocks)
        preferences = json.dumps({
            "categories": random.sample(
                ["events", "services", "marketplace", "community", "announcements"],
                k=random.randint(2, 4)
            ),
            "activity_level": random.choice(["low", "medium", "high"])
        })

        users_data.append({
            "id": i,
            "username": f"user_{i}",
            "community_id": community_id,
            "block_id": block_id,
            "preferences": preferences,
            "created_at": datetime.now() - timedelta(days=random.randint(1, 30)),
            "is_active": True
        })

    items_df = pd.DataFrame(items_data)
    items_df.to_csv("data/items.csv", index=False)

    # Generate Interactions
    interactions_data = []
    interaction_types = ["view", "like", "share", "comment"]

    for i in range(1, 20001):  # 20,000 interactions
        user_id = random.randint(1, 1000)
        item_id = random.randint(1, 5000)
        interaction_type = random.choice(interaction_types)

        # Make interactions more realistic based on user community
        user_community = users_df[users_df['id'] == user_id]['community_id'].iloc[0]
        item_community = items_df[items_df['id'] == item_id]['community_id'].iloc[0]

        # Higher probability of interaction if same community
        if user_community != item_community and random.random() > 0.1:
            continue

        rating = None
        if interaction_type in ["like", "comment"]:
            rating = random.uniform(3.0, 5.0)
        elif interaction_type == "view":
            rating = random.uniform(1.0, 3.0)

        interactions_data.append({
            "id": i,
            "user_id": user_id,
            "item_id": item_id,
            "interaction_type": interaction_type,
            "rating": rating,
            "timestamp": datetime.now() - timedelta(
                days=random.randint(0, 30),
                hours=random.randint(0, 23),
                minutes=random.randint(0, 59)
            )
        })

    interactions_df = pd.DataFrame(interactions_data)
    interactions_df.to_csv("data/interactions.csv", index=False)

    print("Test data generated successfully!")
    print(f"Generated {len(users_df)} users, {len(items_df)} items, and {len(interactions_df)} interactions")


if __name__ == "__main__":
    import os

    os.makedirs("data", exist_ok=True)
    generate_test_data()