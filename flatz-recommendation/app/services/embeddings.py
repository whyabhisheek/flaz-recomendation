from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List
import pickle
import os


class EmbeddingService:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.embeddings_cache = {}

    def get_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a list of texts"""
        return self.model.encode(texts, convert_to_tensor=False)

    def get_text_embedding(self, text: str) -> np.ndarray:
        """Get embedding for a single text"""
        if text in self.embeddings_cache:
            return self.embeddings_cache[text]

        embedding = self.model.encode([text], convert_to_tensor=False)[0]
        self.embeddings_cache[text] = embedding
        return embedding

    def cosine_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Calculate cosine similarity between two embeddings"""
        return np.dot(embedding1, embedding2) / (
                np.linalg.norm(embedding1) * np.linalg.norm(embedding2)
        )

    def save_embeddings(self, filepath: str):
        """Save cached embeddings to file"""
        with open(filepath, 'wb') as f:
            pickle.dump(self.embeddings_cache, f)

    def load_embeddings(self, filepath: str):
        """Load cached embeddings from file"""
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                self.embeddings_cache = pickle.load(f)