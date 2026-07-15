import { useCallback, useEffect, useState } from "react";
import { api } from "./api.js";

function ProgressBar({ value, max }) {
  const pct = Math.min(100, Math.round((value / Math.max(1, max)) * 100));
  return (
    <div className="progress">
      <div className="progress-fill" style={{ width: `${pct}%` }} />
      <span className="progress-label">
        {value} / {max}
      </span>
    </div>
  );
}

function CharacterCard({ character, onGenerate, onCaption, onTrain, onReview }) {
  return (
    <div className="card">
      <div className="card-head">
        <h3>{character.name}</h3>
        <code>{character.id}</code>
        {character.has_lora && <span className="badge">LoRA ✓</span>}
      </div>
      <p className="muted">{character.movie || "no movie assigned"}</p>
      <ProgressBar value={character.approved_images} max={character.target} />
      <div className="actions">
        <button onClick={() => onGenerate(character.id)}>Generate batch</button>
        <button onClick={() => onReview(character.id)}>Review</button>
        <button onClick={() => onCaption(character.id)}>Caption</button>
        <button
          onClick={() => onTrain(character.id)}
          disabled={character.approved_images < 20}
          title={character.approved_images < 20 ? "Need ≥ 20 approved images" : ""}
        >
          Train LoRA
        </button>
      </div>
    </div>
  );
}

function ReviewPanel({ characterId, onClose, onApproved }) {
  const [images, setImages] = useState([]);
  const [selected, setSelected] = useState(new Set());

  useEffect(() => {
    api.pendingImages(characterId).then((rows) => {
      setImages(rows);
      setSelected(new Set(rows.map((r) => r.path))); // pre-select all
    });
  }, [characterId]);

  const toggle = (path) => {
    setSelected((prev) => {
      const next = new Set(prev);
      next.has(path) ? next.delete(path) : next.add(path);
      return next;
    });
  };

  const approve = async () => {
    if (selected.size) await api.approveImages(characterId, [...selected]);
    onApproved();
    onClose();
  };

  return (
    <div className="panel">
      <div className="panel-head">
        <h3>Review — {characterId}</h3>
        <button onClick={onClose}>✕</button>
      </div>
      {images.length === 0 ? (
        <p className="muted">Nothing pending review.</p>
      ) : (
        <>
          <div className="grid">
            {images.map((image) => (
              <figure
                key={image.path}
                className={selected.has(image.path) ? "pick picked" : "pick"}
                onClick={() => toggle(image.path)}
              >
                <img src={api.imageUrl(characterId, image.path)} alt="" loading="lazy" />
                <figcaption>
                  id {image.identity_score?.toFixed(3) ?? "–"}
                </figcaption>
              </figure>
            ))}
          </div>
          <button className="primary" onClick={approve}>
            Approve {selected.size} image(s)
          </button>
        </>
      )}
    </div>
  );
}

function JobsTable({ jobs }) {
  if (!jobs.length) return <p className="muted">Queue is empty.</p>;
  return (
    <table>
      <thead>
        <tr>
          <th>#</th><th>kind</th><th>character</th><th>status</th><th>detail</th>
        </tr>
      </thead>
      <tbody>
        {jobs.map((job) => (
          <tr key={job.id}>
            <td>{job.id}</td>
            <td>{job.kind}</td>
            <td>{job.character_id ?? "–"}</td>
            <td><span className={`status status-${job.status}`}>{job.status}</span></td>
            <td className="muted detail">{job.detail}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [characters, setCharacters] = useState([]);
  const [jobs, setJobs] = useState([]);
  const [reviewing, setReviewing] = useState(null);
  const [error, setError] = useState(null);

  const refresh = useCallback(async () => {
    try {
      const [h, c, j] = await Promise.all([api.health(), api.characters(), api.jobs()]);
      setHealth(h);
      setCharacters(c);
      setJobs(j);
      setError(null);
    } catch (e) {
      setError(String(e.message || e));
    }
  }, []);

  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, 5000);
    return () => clearInterval(timer);
  }, [refresh]);

  const act = (fn) => async (id) => {
    try {
      await fn(id);
      refresh();
    } catch (e) {
      setError(String(e.message || e));
    }
  };

  return (
    <main>
      <header>
        <h1>🎬 AI Movie Studio</h1>
        {health && (
          <span className={health.comfyui_online ? "badge ok" : "badge bad"}>
            ComfyUI {health.comfyui_online ? "online" : "offline"}
          </span>
        )}
      </header>

      {error && <div className="error">{error}</div>}

      <section>
        <h2>Characters</h2>
        <div className="cards">
          {characters.map((character) => (
            <CharacterCard
              key={character.id}
              character={character}
              onGenerate={act(api.generateBatch)}
              onCaption={act(api.caption)}
              onTrain={act(api.train)}
              onReview={setReviewing}
            />
          ))}
          {!characters.length && (
            <p className="muted">
              No characters yet — add a YAML to <code>characters/</code> or POST /characters.
            </p>
          )}
        </div>
      </section>

      {reviewing && (
        <ReviewPanel
          characterId={reviewing}
          onClose={() => setReviewing(null)}
          onApproved={refresh}
        />
      )}

      <section>
        <h2>Generation queue</h2>
        <JobsTable jobs={jobs} />
      </section>
    </main>
  );
}
