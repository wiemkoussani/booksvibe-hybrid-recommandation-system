from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from recommender import HybridRecommender


class RecommendRequest(BaseModel):
    title: Optional[str] = None
    mood: Optional[str] = None
    user_id: Optional[int] = None
    k: int = 15


app = FastAPI(title="BookVibe API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


data_dir = Path(__file__).resolve().parent.parent / "archive"
recommender = HybridRecommender(
    books_csv=data_dir / "books.csv",
    ratings_csv=data_dir / "ratings.csv",
    tags_csv=data_dir / "tags.csv",
    book_tags_csv=data_dir / "book_tags.csv",
)


@app.get("/moods")
def moods() -> Dict[str, List[str]]:
    return {"moods": recommender.get_supported_moods()}


@app.get("/popular")
def popular(limit: int = 12) -> Dict[str, Any]:
    items = recommender.get_popular_titles(limit=limit)
    return {
        "items": [
            {
                "book_id": b.book_id,
                "title": b.title,
                "authors": b.authors,
                "image_url": b.image_url,
                "small_image_url": b.small_image_url,
                "average_rating": b.average_rating,
            }
            for b in items
        ]
    }


@app.post("/recommend")
def recommend(req: RecommendRequest) -> Dict[str, Any]:
    recs = recommender.recommend(
        seed_title=(req.title or None),
        mood=(req.mood or None),
        user_id=req.user_id,
        k=req.k,
    )
    return {"items": recs}


# To run: uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload



