import { useState } from "react";
import { api } from "../api";
import type { TextPredictionResponse } from "../types";
import { EvidenceRow, ErrorBlock } from "../components/Shared";

const EXAMPLES = [
  "Fire crews on scene near Redding, flames visible from the highway",
  "Evacuation order just issued for Paradise, everyone please leave now",
  "Anyone have a good podcast recommendation for a long drive?",
  "Sky turned orange over Chico again, smoke rolling in from somewhere",
  "False alarm near Ashland, turned out to be a controlled burn",
];

export default function Live() {
  const [text, setText] = useState("");
  const [result, setResult] = useState<TextPredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = async (input: string) => {
    setLoading(true);
    setError(null);
    try {
      const r = await api.predictText(input);
      setResult(r);
    } catch (e) {
      setError(String(e));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <div className="page-header">
        <h1>Live Inference</h1>
        <p>
          Runs genuine, live model inference (DistilBERT relevance classifier + spaCy NER +
          OpenStreetMap geocoding) against text you type — not precomputed. Try one of the
          examples, or write your own.
        </p>
      </div>

      <div className="card">
        <textarea
          rows={3}
          placeholder="Type a wildfire-related (or unrelated) social media post..."
          value={text}
          onChange={(e) => setText(e.target.value)}
        />
        <div style={{ display: "flex", gap: 8, marginTop: 10, alignItems: "center" }}>
          <button disabled={!text.trim() || loading} onClick={() => run(text)}>
            {loading ? "Scoring..." : "Score text"}
          </button>
          <span className="muted" style={{ fontSize: 12 }}>or try:</span>
          {EXAMPLES.map((ex) => (
            <button
              key={ex}
              className="secondary"
              style={{ fontSize: 11, padding: "6px 10px" }}
              onClick={() => {
                setText(ex);
                run(ex);
              }}
            >
              {ex.slice(0, 24)}...
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div className="section-gap">
          <ErrorBlock message={error} />
        </div>
      )}

      {result && (
        <div className="card section-gap">
          <div className="card-title">Result — LIVE_MODEL_INFERENCE</div>
          <div style={{ marginBottom: 14 }}>
            <span className="badge badge-medium" style={{ fontSize: 12 }}>
              {result.predicted_label.replaceAll("_", " ")}
            </span>
            <span className="muted" style={{ marginLeft: 10, fontSize: 12 }}>
              relevance probability: {result.relevance_probability.toFixed(3)}
            </span>
          </div>

          <div className="card-title" style={{ marginTop: 4 }}>Label probabilities</div>
          {Object.entries(result.label_probabilities)
            .sort((a, b) => b[1] - a[1])
            .map(([label, prob]) => (
              <EvidenceRow key={label} label={label.replaceAll("_", " ")} value={prob} />
            ))}

          <div className="card-title" style={{ marginTop: 16 }}>Extracted locations</div>
          {result.extracted_locations.length === 0 && (
            <div className="muted" style={{ fontSize: 12.5 }}>
              No place names detected (or NER missed them — see docs/error_analysis.md for known
              limitations of the small spaCy model).
            </div>
          )}
          {result.extracted_locations.map((loc, i) => (
            <div key={i} className="post-meta" style={{ marginBottom: 6 }}>
              <span className="badge" style={{ background: "var(--bg-3)", color: "var(--text-1)" }}>
                {loc.raw_text}
              </span>
              <span className="muted" style={{ fontSize: 11 }}>{loc.place_type}</span>
              {loc.latitude !== null ? (
                <span className="mono muted" style={{ fontSize: 11 }}>
                  {loc.latitude.toFixed(3)}, {loc.longitude!.toFixed(3)} (confidence {loc.geocode_confidence.toFixed(2)})
                </span>
              ) : (
                <span className="muted" style={{ fontSize: 11 }}>unresolved</span>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
