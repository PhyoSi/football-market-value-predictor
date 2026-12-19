import { useEffect, useMemo, useRef, useState } from "react";
import {
  Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis, CartesianGrid,
} from "recharts";

const API = import.meta.env.VITE_API_URL || "";

function fmtEUR(v) {
  if (v == null) return "—";
  if (v >= 1_000_000) return `€${(v / 1_000_000).toFixed(1)}m`;
  return `€${Math.round(v / 1000)}k`;
}

const EDITABLE = [
  { key: "age", label: "Age at season end", min: 14, max: 45, step: 1 },
  { key: "appearances", label: "Appearances", min: 0, max: 60, step: 1 },
  { key: "minutes_played", label: "Minutes played", min: 0, max: 4000, step: 10 },
  { key: "goals", label: "Goals", min: 0, max: 50, step: 1 },
  { key: "assists", label: "Assists", min: 0, max: 30, step: 1 },
  { key: "starts", label: "Starts", min: 0, max: 60, step: 1 },
];

function SoccerIcon() {
  return (
    <svg className="icon" width="30" height="30" viewBox="0 0 24 24" fill="none"
         stroke="#548cff" strokeWidth="1.6" strokeLinejoin="round" aria-hidden="true">
      <circle cx="12" cy="12" r="9" />
      <path d="M12 8.2l3.1 2.3-1.2 3.7h-3.8L8.9 10.5 12 8.2z" fill="#548cff" stroke="none" />
      <path d="M12 3v5.2M20.6 9.3l-5.5 1.2M16.9 19.4l-2.8-5.2M7.1 19.4l2.8-5.2M3.4 9.3l5.5 1.2" />
    </svg>
  );
}

function AlertIcon() {
  return (
    <svg className="icon" width="18" height="18" viewBox="0 0 24 24" fill="none"
         stroke="#050505" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M10.7 3.9L2.9 17.5A2 2 0 0 0 4.6 20.5h14.8a2 2 0 0 0 1.7-3L13.3 3.9a2 2 0 0 0-2.6 0z" />
      <path d="M12 9v4.5" />
      <path d="M12 17.2h.01" />
    </svg>
  );
}

export default function App() {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState([]);
  const [profile, setProfile] = useState(null);
  const [seasonIdx, setSeasonIdx] = useState(0);
  const [overrides, setOverrides] = useState({});
  const [prediction, setPrediction] = useState(null);
  const [leaderboard, setLeaderboard] = useState([]);
  const [showActuals, setShowActuals] = useState(false); // spoiler-free by default
  const [health, setHealth] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [searching, setSearching] = useState(false);
  const [leaderboardLoading, setLeaderboardLoading] = useState(false);
  const searchRef = useRef(null);

  const template = useMemo(() => {
    if (!profile || !profile.seasons.length) return null;
    return profile.seasons[Math.min(seasonIdx, profile.seasons.length - 1)];
  }, [profile, seasonIdx]);

  async function api(path, options) {
    const res = await fetch(`${API}${path}`, options);
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `Request failed (${res.status})`);
    }
    return res.json();
  }

  useEffect(() => {
    api("/health").then(setHealth).catch(() => setHealth({ artifacts_ready: false, unreachable: true }));
    setLeaderboardLoading(true);
    // Always ranked by predicted value; the toggle only adds actual/error columns.
    api(`/api/leaderboard?limit=25&sort_by=predicted&include_actuals=${showActuals}`)
      .then((d) => setLeaderboard(d.rows))
      .catch(() => setLeaderboard([]))
      .finally(() => setLeaderboardLoading(false));
  }, [showActuals]);

  // Efficiency: "/" focuses the search box (unless already typing somewhere).
  useEffect(() => {
    const onKey = (e) => {
      const tag = (e.target?.tagName || "").toLowerCase();
      if (e.key === "/" && !["input", "select", "textarea"].includes(tag)) {
        e.preventDefault();
        searchRef.current?.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    if (query.trim().length < 2) { setResults([]); setSearching(false); return; }
    setSearching(true);
    const t = setTimeout(() => {
      api(`/api/players?q=${encodeURIComponent(query)}&limit=10`)
        .then(setResults)
        .catch(() => setResults([]))
        .finally(() => setSearching(false));
    }, 300);
    return () => clearTimeout(t);
  }, [query]);

  async function selectPlayer(playerId) {
    setError(""); setLoading(true);
    try {
      const p = await api(`/api/players/${playerId}?include_actuals=true`); // chart shows Transfermarkt actuals
      setProfile(p);
      const idx = p.seasons.length - 1;
      setSeasonIdx(idx);
      initOverrides(p.seasons[idx]);
      setPrediction(null);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  function initOverrides(row) {
    if (!row) return;
    const o = {};
    for (const f of EDITABLE) o[f.key] = row[f.key] ?? 0;
    setOverrides(o);
  }

  function changeSeason(idx) {
    setSeasonIdx(Number(idx));
    initOverrides(profile.seasons[Number(idx)]);
    setPrediction(null);
  }

  function goBack() {
    setProfile(null);
    setPrediction(null);
    setError("");
    // Keep query/results so the main page resumes where the user left off.
  }

  // Effective (possibly overridden) value for a field of the template row.
  const eff = (key) => Number(overrides[key] ?? template?.[key] ?? 0);

  // Error prevention: league minutes in the training data never exceed
  // 90 per appearance and starts can never exceed appearances.
  const validationError = (() => {
    if (!template) return "";
    if (eff("starts") > eff("appearances")) {
      return `Starts (${eff("starts")}) cannot exceed appearances (${eff("appearances")}).`;
    }
    if (eff("appearances") > 0 && eff("minutes_played") > eff("appearances") * 90) {
      return `Minutes (${eff("minutes_played")}) exceed 90 × ${eff("appearances")} appearances — league data is capped at 90 minutes per match.`;
    }
    return "";
  })();

  function updateOverride(key, value) {
    setOverrides({ ...overrides, [key]: Number(value) });
    setPrediction(null); // previous result no longer matches the inputs
  }

  async function runPredict() {
    if (!profile || !template) return;
    setError(""); setLoading(true);
    try {
      const body = {
        player_id: profile.player_id,
        season: template.season,
        league: template.league,
        reveal_actual: true,  // user has committed to a prediction: reveal the historical actual
        overrides: Object.fromEntries(
          EDITABLE.map((f) => [f.key, Number(overrides[f.key] ?? template[f.key] ?? 0)])
        ),
      };
      const pred = await api("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      setPrediction(pred);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  // Chart series: Transfermarkt post-season ACTUAL values only - no predicted
  // or previous-value series is plotted on the graph.
  const chartData = (profile?.seasons || [])
    .filter((s) => s.market_value != null)
    .map((s) => ({
      season: s.season,
      value: +(s.market_value / 1_000_000).toFixed(1),
    }));

  return (
    <div className="app">
      <header>
        <h1><SoccerIcon /> Football Market Value Predictor</h1>
        <p>
          Forecasts each player's first Transfermarkt valuation <em>after</em> a completed season,
          from season-end performance, career history, role, injuries and previous values.
          Ensemble test MdAPE ≈ 8.5%.
        </p>
        {health?.unreachable && (
          <p className="warn" role="alert">
            <AlertIcon /> <span>Cannot reach the API on port 8000 — start it with the uvicorn command from the README (terminal 1), then refresh.</span>
          </p>
        )}
        {health && !health.unreachable && !health.artifacts_ready && (
          <p className="warn" role="alert">
            <AlertIcon /> <span>Model artifacts not found on the server — run{" "}
            <code>python src/train_model.py --save-artifacts backend/artifacts</code> then restart the API.</span>
          </p>
        )}
      </header>

      <details className="card help">
        <summary>How predictions work</summary>
        <ul>
          <li><strong>Timing:</strong> features are frozen at season end; the target is the first valuation <em>after</em> the season. This forecasts the upcoming post-season update — not a live mid-season value.</li>
          <li><strong>Inputs:</strong> completed-season stats you can edit, plus template-held history (previous value, career totals, role, injuries, team context) from the selected dataset season.</li>
          <li><strong>Strongest signal:</strong> the previous published value — Transfermarkt values are sticky, so the model mostly predicts the <em>update</em> to that value.</li>
          <li><strong>Uncertainty:</strong> the range shown is ±8.5% (validation MdAPE) — a typical error, not a guarantee.</li>
          <li><strong>Graph:</strong> shows Transfermarkt actual post-season values only (no predicted series). Leaderboard actuals are hidden unless the backtest toggle is on.</li>
        </ul>
      </details>

      <section className="card search-card">
        <label htmlFor="player-search">Search player</label>
        <input
          id="player-search"
          ref={searchRef}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="e.g. Yamal, Haaland, Saka…"
          aria-label="Search players by name"
        />
        <p className="muted">
          {searching ? "Searching…" : "Tip: press / to focus search · at least 2 characters"}
        </p>
        {results.length > 0 && (
          <ul className="results">
            {results.map((p) => (
              <li key={p.player_id}>
                <button onClick={() => selectPlayer(p.player_id)}>
                  <strong>{p.player_name}</strong> · {p.club_name} ({p.league}) · {p.position} ·
                  age {p.age} · {p.season}
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>

      {error && (
        <p className="error" role="alert">
          <span>{error}</span>
          <button type="button" className="link" onClick={() => setError("")}>Dismiss</button>
        </p>
      )}
      {loading && <p role="status">Working…</p>}

      {profile && template && (
        <>
          <section className="grid">
            <div className="card">
              <button type="button" className="btn-secondary back-btn" onClick={goBack}>
                <svg className="icon" width="16" height="16" viewBox="0 0 24 24" fill="none"
                     stroke="#050505" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M19 12H5" /><path d="m11 18-6-6 6-6" />
                </svg>
                Back to main page
              </button>
              <h2>{profile.player_name}</h2>
              <p>
                {profile.position} · {profile.nationality} · {template.club_name} ({template.league})
              </p>
              <label htmlFor="season-select">Season (template)</label>
              <select id="season-select" value={seasonIdx} onChange={(e) => changeSeason(e.target.value)}>
                {profile.seasons.map((s, i) => (
                  <option key={s.season + s.league} value={i}>
                    {s.season} — {s.league}
                  </option>
                ))}
              </select>
              <h3>Transfermarkt actual values (€m)</h3>
              <div role="img" aria-label="Line chart of published market values by season">
              <ResponsiveContainer width="100%" height={220}>
                <LineChart data={chartData}>
                  <CartesianGrid stroke="#d8e1f5" strokeDasharray="3 3" />
                  <XAxis dataKey="season" tick={{ fill: "#050505", fontSize: 12 }} />
                  <YAxis tick={{ fill: "#050505", fontSize: 12 }} />
                  <Tooltip
                    formatter={(v) => [`€${v}m`, "Value"]}
                    contentStyle={{ background: "#ffffff", border: "1px solid #d8e1f5", borderRadius: 8, color: "#050505" }}
                  />
                  <Line type="monotone" dataKey="value" stroke="#548cff" strokeWidth={2.5} dot={{ fill: "#548cff" }} />
                </LineChart>
              </ResponsiveContainer>
              </div>

            </div>

            <div className="card">
              <h2>Estimate next valuation</h2>
              <p className="muted">
                Edit the completed-season stats (other features stay at this template season's values),
                then predict the first valuation after season end.
              </p>
              {EDITABLE.map((f) => (
                <div key={f.key} className="slider-row">
                  <label htmlFor={`field-${f.key}`}>{f.label}</label>
                  <input
                    id={`field-${f.key}`}
                    type="range"
                    min={f.min} max={f.max} step={f.step}
                    value={overrides[f.key] ?? template[f.key] ?? 0}
                    onChange={(e) => updateOverride(f.key, e.target.value)}
                    aria-valuetext={`${f.label}: ${overrides[f.key] ?? template[f.key] ?? 0}`}
                  />
                  <span>{overrides[f.key] ?? template[f.key] ?? 0}</span>
                </div>
              ))}
              {validationError && (
                <p className="error" role="alert">{validationError}</p>
              )}
              <button className="primary" onClick={runPredict} disabled={loading || !!validationError}>
                {loading ? "Predicting…" : "Predict market value"}
              </button>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => { initOverrides(template); setPrediction(null); }}
                disabled={loading}
              >
                Reset stats
              </button>
              {prediction && (
                <div className="prediction" aria-live="polite">
                  <div className="pred-big">{fmtEUR(prediction.predicted_market_value)}</div>
                  <p>
                    Range {fmtEUR(prediction.predicted_low)} – {fmtEUR(prediction.predicted_high)}
                    {prediction.predicted_change_pct_vs_prev != null && (
                      <> · {prediction.predicted_change_pct_vs_prev > 0 ? "+" : ""}
                        {prediction.predicted_change_pct_vs_prev}% vs previous value ({fmtEUR(prediction.prev_market_value)})</>
                    )}
                  </p>
                  <p className="muted">
                    Actual post-season value that season: {fmtEUR(prediction.actual_market_value)} ({prediction.actual_valuation_date})
                    {prediction.actual_market_value > 0 && (
                      <> · Error {(((prediction.predicted_market_value - prediction.actual_market_value) / prediction.actual_market_value) * 100).toFixed(1)}%</>
                    )}
                  </p>
                </div>
              )}
            </div>
          </section>
        </>
      )}

      {!profile && (
      <section className="card">
        <h2>Leaderboard — latest season (ranked by predicted value{showActuals ? ", actuals shown" : ""})</h2>
        <label className="toggle-row">
          <input
            type="checkbox"
            checked={showActuals}
            onChange={(e) => setShowActuals(e.target.checked)}
          />
          Show actuals (backtest view)
        </label>
        {leaderboardLoading && <p className="muted" role="status">Loading leaderboard…</p>}
        <table>
          <thead>
            <tr>
              <th scope="col">#</th><th scope="col">Player</th><th scope="col">Club</th><th scope="col">League</th><th scope="col">Age</th>
              {showActuals && <th scope="col">Actual</th>}
              <th scope="col">Predicted</th>
              {showActuals && <th scope="col">Error %</th>}
            </tr>
          </thead>
          <tbody>
            {leaderboard.map((r, i) => (
              <tr key={r.player_id + r.league}>
                <td>{i + 1}</td>
                <td><button className="link" onClick={() => selectPlayer(r.player_id)}>{r.player_name}</button></td>
                <td>{r.club_name}</td><td>{r.league}</td><td>{r.age}</td>
                {showActuals && <td>{fmtEUR(r.actual_market_value)}</td>}
                <td>{fmtEUR(r.predicted_market_value)}</td>
                {showActuals && (
                  <td>{r.predicted_market_value ? `${(((r.predicted_market_value - r.actual_market_value) / r.actual_market_value) * 100).toFixed(1)}%` : "—"}</td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </section>
      )}

      <footer>
        Model: LightGBM/XGBoost/CatBoost ensemble on log market value · Features frozen at season end ·
        Target: first valuation after season end · Data: Transfermarkt datasets (2018/19–2025/26)
      </footer>
    </div>
  );
}
