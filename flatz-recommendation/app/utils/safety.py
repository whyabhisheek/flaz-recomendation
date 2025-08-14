from typing import List, Dict
from datetime import datetime, timedelta
from collections import defaultdict


class SafetyFilter:
    def __init__(self):
        self.creator_frequency_cap = 3  # Max items per creator in feed
        self.min_quality_score = 0.3
        self.blocked_creators = set()

    def filter_items(self, items: List[Dict], user_community: int) -> List[Dict]:
        """Apply safety and policy filters"""
        filtered_items = []
        creator_count = defaultdict(int)

        for item in items:
            # Community isolation - only show items from same community
            if item.get('community_id') != user_community:
                continue

            # Quality filter
            if item.get('quality_score', 0) < self.min_quality_score:
                continue

            # Creator frequency cap
            creator_id = item.get('creator_id')
            if creator_count[creator_id] >= self.creator_frequency_cap:
                continue

            # Blocked creators
            if creator_id in self.blocked_creators:
                continue

            filtered_items.append(item)
            creator_count[creator_id] += 1

        return filtered_items

    def add_blocked_creator(self, creator_id: int):
        """Add creator to blocklist"""
        self.blocked_creators.add(creator_id)

    def remove_blocked_creator(self, creator_id: int):
        """Remove creator from blocklist"""
        self.blocked_creators.discard(creator_id)