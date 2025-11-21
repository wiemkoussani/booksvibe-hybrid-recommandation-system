from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Book:
    book_id: int
    title: str
    authors: str
    image_url: str
    small_image_url: str
    average_rating: float


class HybridRecommender:
    def __init__(
        self,
        books_csv: Path,
        ratings_csv: Path,
        tags_csv: Path,
        book_tags_csv: Path,
    ) -> None:
        self.books_csv = Path(books_csv)
        self.ratings_csv = Path(ratings_csv)
        self.tags_csv = Path(tags_csv)
        self.book_tags_csv = Path(book_tags_csv)

        self.books: pd.DataFrame = pd.DataFrame()
        self.ratings: pd.DataFrame = pd.DataFrame()
        self.tags: pd.DataFrame = pd.DataFrame()
        self.book_tags: pd.DataFrame = pd.DataFrame()

        self.book_id_to_idx: Dict[int, int] = {}
        self.idx_to_book_id: List[int] = []

        self.tfidf_matrix: Optional[csr_matrix] = None
        self.tfidf_vectorizer: Optional[TfidfVectorizer] = None
        self.item_item_sim: Optional[np.ndarray] = None

        self.mood_to_keywords: Dict[str, List[str]] = self._default_mood_lexicon()

        self._load()
        self._build_content_vectors()
        self._build_item_item_similarity()

    def _load(self) -> None:
        # Books
        books = pd.read_csv(self.books_csv)
        books = books[
            [
                "id",
                "book_id",
                "title",
                "authors",
                "average_rating",
                "image_url",
                "small_image_url",
            ]
        ].rename(columns={"id": "goodreads_book_id"})

        # Ratings
        ratings = pd.read_csv(self.ratings_csv)

        # Tags
        tags = pd.read_csv(self.tags_csv)
        book_tags = pd.read_csv(self.book_tags_csv)

        # Some datasets use goodreads_book_id; ratings use book_id referencing books.csv id
        # Here ratings.book_id corresponds to books.id (renamed to goodreads_book_id above)
        # Build lookup by goodreads_book_id
        self.books = books.dropna(subset=["title"]).copy()
        self.ratings = ratings.copy()
        self.tags = tags.copy()
        self.book_tags = book_tags.copy()

        # Build tag strings per book using top-N tags
        merged = self.book_tags.merge(self.tags, on="tag_id", how="left")
        merged = merged.merge(
            self.books[["goodreads_book_id", "title"]],
            left_on="goodreads_book_id",
            right_on="goodreads_book_id",
            how="left",
        )
        # Keep most frequent tags per book
        merged.sort_values(["goodreads_book_id", "count"], ascending=[True, False], inplace=True)
        top_tags = merged.groupby("goodreads_book_id").head(25)
        tag_text = (
            top_tags.groupby("goodreads_book_id")["tag_name"].apply(
                lambda s: " ".join(str(x) for x in s if pd.notna(x))
            )
        )
        self.books = self.books.merge(tag_text.rename("tag_text"), on="goodreads_book_id", how="left")
        self.books["tag_text"].fillna("", inplace=True)

        # Indexing
        self.idx_to_book_id = self.books["goodreads_book_id"].astype(int).tolist()
        self.book_id_to_idx = {b: i for i, b in enumerate(self.idx_to_book_id)}

    def _build_content_vectors(self) -> None:
        def row_text(row: pd.Series) -> str:
            fields = [str(row.get("title", "")), str(row.get("authors", "")), str(row.get("tag_text", ""))]
            return " ".join(fields)

        corpus = self.books.apply(row_text, axis=1).fillna("")
        vectorizer = TfidfVectorizer(stop_words="english", max_features=50000)
        tfidf = vectorizer.fit_transform(corpus)
        self.tfidf_vectorizer = vectorizer
        self.tfidf_matrix = tfidf.tocsr()

    def _build_item_item_similarity(self) -> None:
        # Build a sparse user-item matrix: users x items (books.id/goodreads_book_id)
        ratings = self.ratings.copy()
        # Map rating book_id (which refers to books.id) to index by aligning with books.goodreads_book_id
        valid = ratings[ratings["book_id"].isin(self.book_id_to_idx.keys())]
        if valid.empty:
            self.item_item_sim = None
            return

        user_ids = valid["user_id"].astype(int).unique()
        user_to_idx = {u: i for i, u in enumerate(user_ids)}

        item_idx = valid["book_id"].map(self.book_id_to_idx).astype(int)
        user_idx = valid["user_id"].map(user_to_idx).astype(int)
        data = valid["rating"].astype(float)
        mat = csr_matrix((data, (user_idx, item_idx)), shape=(len(user_ids), len(self.idx_to_book_id)))

        # Compute cosine similarity between items
        # Use small chunk to prevent memory blowups on huge matrices
        sim = cosine_similarity(mat.T, dense_output=False)
        # Convert to dense if reasonably small; otherwise keep sparse
        try:
            self.item_item_sim = sim.toarray()
        except Exception:
            self.item_item_sim = None

    def _default_mood_lexicon(self) -> Dict[str, List[str]]:
        return {
            "happy": ["happy", "uplifting", "feel-good", "heartwarming", "joy", "funny"],
            "sad": ["sad", "tragic", "tearjerker", "melancholy", "grief"],
            "romantic": ["romance", "love", "romantic", "relationships"],
            "adventurous": ["adventure", "quest", "journey", "action", "exploration"],
            "mysterious": ["mystery", "mysteries", "whodunit", "detective", "noir"],
            "dark": ["dark", "grim", "horror", "gothic", "dystopia"],
            "inspiring": ["inspiring", "inspirational", "motivation", "overcoming"],
            "relaxing": ["cozy", "light", "slice-of-life", "comfort"],
            "funny": ["humor", "funny", "comedy", "satire"],
        }

    def get_supported_moods(self) -> List[str]:
        return sorted(self.mood_to_keywords.keys())

    def get_popular_titles(self, limit: int = 12) -> List[Book]:
        df = self.books.copy()
        df = df.sort_values("average_rating", ascending=False).head(limit)
        return [
            Book(
                book_id=int(row.goodreads_book_id),
                title=str(row.title),
                authors=str(row.authors),
                image_url=str(row.image_url),
                small_image_url=str(row.small_image_url),
                average_rating=float(row.average_rating),
            )
            for _, row in df.iterrows()
        ]

    def _content_similar(self, seed_idx: int, top_k: int) -> List[Tuple[int, float]]:
        if self.tfidf_matrix is None:
            return []
        seed_vec = self.tfidf_matrix[seed_idx]
        sims = cosine_similarity(seed_vec, self.tfidf_matrix)[0]
        sims[seed_idx] = 0.0
        top_idx = np.argsort(-sims)[:top_k]
        return [(int(i), float(sims[i])) for i in top_idx]

    def _content_similar_from_text(self, text: str, top_k: int) -> List[Tuple[int, float]]:
        if self.tfidf_matrix is None or self.tfidf_vectorizer is None:
            return []
        vec = self.tfidf_vectorizer.transform([text])
        sims = cosine_similarity(vec, self.tfidf_matrix)[0]
        top_idx = np.argsort(-sims)[:top_k]
        return [(int(i), float(sims[i])) for i in top_idx]

    def _collab_similar(self, seed_idx: int, top_k: int) -> List[Tuple[int, float]]:
        if self.item_item_sim is None:
            return []
        sims = self.item_item_sim[seed_idx]
        sims = sims.copy()
        sims[seed_idx] = 0.0
        top_idx = np.argsort(-sims)[:top_k]
        return [(int(i), float(sims[i])) for i in top_idx]

    def _mood_score(self, idx: int, mood: str) -> float:
        if not mood:
            return 0.0
        keywords = self.mood_to_keywords.get(mood, [])
        text = (
            str(self.books.iloc[idx].get("title", ""))
            + " "
            + str(self.books.iloc[idx].get("authors", ""))
            + " "
            + str(self.books.iloc[idx].get("tag_text", ""))
        ).lower()
        score = 0
        for kw in keywords:
            if kw in text:
                score += 1
        return float(score)

    def _user_profile_text(self, user_id: Optional[int]) -> Optional[str]:
        if user_id is None:
            return None
        user_ratings = self.ratings[self.ratings["user_id"] == user_id]
        if user_ratings.empty:
            return None
        # Favor positively rated books
        top = user_ratings[user_ratings["rating"] >= 4].sort_values("rating", ascending=False).head(50)
        if top.empty:
            top = user_ratings.sort_values("rating", ascending=False).head(50)
        # Build a pseudo document of liked books
        liked_ids = top["book_id"].astype(int).tolist()
        liked_idxs = [self.book_id_to_idx[b] for b in liked_ids if b in self.book_id_to_idx]
        texts = []
        for i in liked_idxs:
            row = self.books.iloc[i]
            texts.append(f"{row.title} {row.authors} {row.tag_text}")
        return " ".join(texts) if texts else None

    def recommend(
        self,
        seed_title: Optional[str] = None,
        mood: Optional[str] = None,
        user_id: Optional[int] = None,
        k: int = 15,
    ) -> List[Dict[str, object]]:
        # Determine seeds
        seed_idx: Optional[int] = None
        if seed_title:
            # simple match by casefolded title substring
            matches = self.books[self.books["title"].str.contains(seed_title, case=False, na=False)]
            if not matches.empty:
                seed_idx = int(matches.index[0])

        scores = np.zeros(len(self.books), dtype=float)
        weights = {"content": 0.45, "collab": 0.35, "mood": 0.20}

        # Content-based
        if seed_idx is not None:
            for idx, s in self._content_similar(seed_idx, top_k=min(1000, len(self.books))):
                scores[idx] += weights["content"] * s
        else:
            profile_text = self._user_profile_text(user_id)
            if profile_text:
                for idx, s in self._content_similar_from_text(profile_text, top_k=min(1000, len(self.books))):
                    scores[idx] += weights["content"] * s

        # Collaborative
        if seed_idx is not None:
            for idx, s in self._collab_similar(seed_idx, top_k=min(1000, len(self.books))):
                scores[idx] += weights["collab"] * s

        # Mood
        if mood:
            # Normalize mood scores by max to keep within [0,1]
            mood_scores = np.array([self._mood_score(i, mood) for i in range(len(self.books))], dtype=float)
            if mood_scores.max() > 0:
                mood_scores = mood_scores / mood_scores.max()
            scores += weights["mood"] * mood_scores

        # Penalize the seed itself
        if seed_idx is not None:
            scores[seed_idx] = -1.0

        top_idx = np.argsort(-scores)[:k]
        results: List[Dict[str, object]] = []
        for i in top_idx:
            row = self.books.iloc[i]
            results.append(
                {
                    "book_id": int(row.goodreads_book_id),
                    "title": str(row.title),
                    "authors": str(row.authors),
                    "image_url": str(row.image_url),
                    "small_image_url": str(row.small_image_url),
                    "average_rating": float(row.average_rating),
                    "score": float(scores[i]),
                }
            )

        return results



