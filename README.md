# BookVibe - Système de Recommandation de Livres par Humeur

Recommandation hybride:
- Filtrage basé sur le contenu (TF‑IDF: titre + auteurs + tags)
- Filtrage collaboratif (similarité item‑item sur matrice utilisateurs × livres)
- Filtrage émotionnel (mappage humeur → mots‑clés vers tags)

Les jeux de données doivent être dans `archive/` (déjà fournis):
- `books.csv`, `ratings.csv`, `tags.csv`, `book_tags.csv`

## Stack retenue: Next.js (frontend) + FastAPI (backend)

### Backend (FastAPI)
1) Installer les dépendances Python:
```bash
pip install -r requirements.txt
```
2) Lancer l'API (port 8000):
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### Frontend (Next.js)
1) Installer (depuis le dossier `frontend/`):
```bash
cd frontend
npm install
```

2) Démarrer le frontend (port 3000):
```bash
npm run dev
```
3) Ouvrir `http://localhost:3000`

## Notes Techniques
- TF‑IDF (anglais) limité à 50 000 features.
- Tags les plus fréquents (top‑25) par livre concaténés.
- Similarité item‑item (cosine) depuis les notes.
- Pondérations par défaut: contenu 0.45, collaboratif 0.35, humeur 0.20.
- Les humeurs disponibles sont exposées par `/moods`.



