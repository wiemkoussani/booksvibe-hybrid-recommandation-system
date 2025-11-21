import { useEffect, useMemo, useState } from 'react'

type Book = {
  book_id: number
  title: string
  authors: string
  image_url: string
  small_image_url: string
  average_rating: number
  score?: number
}

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || 'http://localhost:8000'

export default function Home() {
  const [moods, setMoods] = useState<string[]>([])
  const [popular, setPopular] = useState<Book[]>([])

  const [title, setTitle] = useState('')
  const [mood, setMood] = useState('')
  const [userId, setUserId] = useState('')
  const [loading, setLoading] = useState(false)
  const [items, setItems] = useState<Book[] | null>(null)

  useEffect(() => {
    fetch(`${API_BASE}/moods`).then(r => r.json()).then(d => setMoods(d.moods || []))
    fetch(`${API_BASE}/popular`).then(r => r.json()).then(d => setPopular(d.items || []))
  }, [])

  const canSubmit = useMemo(() => true, [])

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault()
    setLoading(true)
    try {
      const body = {
        title: title || null,
        mood: mood || null,
        user_id: userId ? Number(userId) : null,
        k: 15,
      }
      const r = await fetch(`${API_BASE}/recommend`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body)
      })
      const d = await r.json()
      setItems(d.items || [])
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="container">
      <header className="header">
        <div className="brand">BookVibe</div>
        <nav>
          <a href="#">Accueil</a>
        </nav>
      </header>

      <main>
        <section className="hero">
          <h1>Trouvez le livre parfait selon votre humeur</h1>
          <p>Recommandations hybrides: contenu, collaboratif et émotions.</p>
          <form onSubmit={onSubmit} className="search">
            <div className="grid">
              <div>
                <label htmlFor="title">Titre</label>
                <input id="title" value={title} onChange={e => setTitle(e.target.value)} placeholder="Ex: Harry Potter" />
              </div>
              <div>
                <label htmlFor="mood">Humeur</label>
                <select id="mood" value={mood} onChange={e => setMood(e.target.value)}>
                  <option value="">— Aucune —</option>
                  {moods.map(m => (
                    <option key={m} value={m}>{m[0].toUpperCase() + m.slice(1)}</option>
                  ))}
                </select>
              </div>
              <div>
                <label htmlFor="user_id">ID Utilisateur</label>
                <input id="user_id" value={userId} onChange={e => setUserId(e.target.value)} placeholder="Ex: 314" />
              </div>
            </div>
            <button className="btn" disabled={!canSubmit || loading}>{loading ? 'Chargement...' : 'Recommander'}</button>
          </form>
        </section>

        <section>
          <h2>Résultats</h2>
          <div className="cards">
            {(items || popular).map(b => (
              <article className="card" key={`${b.book_id}-${b.title}`}>
                <div className="img-wrap">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={(b.small_image_url || b.image_url)} alt={b.title} />
                </div>
                <div className="content">
                  <h3>{b.title}</h3>
                  <p className="authors">{b.authors}</p>
                  <div className="meta">
                    <span>★ {b.average_rating.toFixed(2)}</span>
                    {typeof b.score === 'number' && <span>Score {b.score.toFixed(3)}</span>}
                  </div>
                </div>
              </article>
            ))}
          </div>
        </section>
      </main>

      <footer className="footer">© 2025 BookVibe</footer>
    </div>
  )
}


