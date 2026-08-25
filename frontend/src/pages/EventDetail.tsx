import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { MapContainer, TileLayer, CircleMarker } from "react-leaflet";
import "leaflet/dist/leaflet.css";
import { api } from "../api";
import type { EventDetailResponse } from "../types";
import { EvidenceRow, ErrorBlock, LoadingBlock, ProvenanceBadge, fmtDate } from "../components/Shared";

export default function EventDetail() {
  const { eventId } = useParams<{ eventId: string }>();
  const [data, setData] = useState<EventDetailResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!eventId) return;
    setData(null);
    api
      .getEvent(eventId)
      .then(setData)
      .catch((e) => setError(String(e)));
  }, [eventId]);

  if (error) return <ErrorBlock message={error} />;
  if (!data) return <LoadingBlock />;

  const { event, explanation, related_posts } = data;

  return (
    <div>
      <div className="page-header">
        <Link to="/events" style={{ fontSize: 12, color: "var(--text-2)" }}>
          ← back to events
        </Link>
        <h1 style={{ marginTop: 8 }}>
          {event.event_id} <span className="mono muted" style={{ fontSize: 13, fontWeight: 400 }}>{event.region}</span>
        </h1>
        <p>
          {event.label_is_wildfire ? "Real wildfire (FIRMS satellite detection)" : "Constructed negative event (no real fire detected)"} ·
          {" "}{event.n_detections} raw satellite detections · {event.duration_days.toFixed(1)} day span
        </p>
      </div>

      <div className="two-col">
        <div>
          <div className="card">
            <div className="card-title">Why was this event flagged?</div>
            <EvidenceRow label="Visual evidence" value={explanation.evidence.vision_probability} />
            <EvidenceRow label="Text evidence" value={explanation.evidence.text_probability} />
            <EvidenceRow label="Spatial compatibility" value={explanation.evidence.spatial_compatibility} />
            <EvidenceRow label="Temporal compatibility" value={explanation.evidence.temporal_compatibility} />
            <EvidenceRow label="Data quality" value={explanation.evidence.data_quality} />
            <div style={{ borderTop: "1px solid var(--border)", marginTop: 12, paddingTop: 12 }}>
              <EvidenceRow label="Baseline (weighted sum)" value={explanation.baseline_confidence} />
              <EvidenceRow label="Learned fusion (GBM)" value={explanation.learned_confidence} />
            </div>
            <div className="callout" style={{ marginTop: 10 }}>{explanation.note}</div>
            {event.vision_uncertain && (
              <div className="callout" style={{ marginTop: 8, borderLeftColor: "var(--warn)" }}>
                Vision evidence for this event is simulated as <strong>uncertain</strong> (cloud
                cover / no clear imagery). This is where corroborating evidence matters most —
                see the Model Performance page's ablation results.
              </div>
            )}
          </div>

          <div className="card section-gap">
            <div className="card-title">Corroborating posts ({related_posts.length})</div>
            {related_posts.length === 0 && <div className="empty-state">No posts attached.</div>}
            {related_posts.map((p) => (
              <div className="post-card" key={p.post_id}>
                <p className="post-text">"{p.text}"</p>
                <div className="post-meta">
                  <ProvenanceBadge provenance={p.provenance} />
                  <span className="badge" style={{ background: "var(--bg-3)", color: "var(--text-1)" }}>
                    {p.label}
                  </span>
                  <span className="muted" style={{ fontSize: 11 }}>
                    {fmtDate(p.created_at)}
                  </span>
                  {p.place_mentioned && (
                    <span className="muted" style={{ fontSize: 11 }}>
                      mentions: {p.place_mentioned}
                    </span>
                  )}
                  <span
                    className="muted"
                    style={{ fontSize: 11, marginLeft: "auto", fontStyle: "italic" }}
                    title="Ground-truth construction label, not model output"
                  >
                    {p.kind.replaceAll("_", " ")}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div>
          <div className="card" style={{ padding: 0, overflow: "hidden" }}>
            <MapContainer center={[event.latitude, event.longitude]} zoom={9} style={{ height: 240, width: "100%" }}>
              <TileLayer
                attribution='&copy; OpenStreetMap contributors'
                url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
              />
              <CircleMarker
                center={[event.latitude, event.longitude]}
                radius={8}
                pathOptions={{ color: "#ff8a3d", fillColor: "#ff8a3d", fillOpacity: 0.8 }}
              />
            </MapContainer>
          </div>

          <div className="card section-gap">
            <div className="card-title">Event metadata</div>
            <table>
              <tbody>
                <tr>
                  <td className="text-cell">Coordinates</td>
                  <td>
                    {event.latitude.toFixed(4)}, {event.longitude.toFixed(4)}
                  </td>
                </tr>
                <tr>
                  <td className="text-cell">Start</td>
                  <td>{fmtDate(event.event_start)}</td>
                </tr>
                <tr>
                  <td className="text-cell">End</td>
                  <td>{fmtDate(event.event_end)}</td>
                </tr>
                <tr>
                  <td className="text-cell">Nearest known place</td>
                  <td className="text-cell">
                    {event.linked_place} ({event.linked_place_distance_km?.toFixed(1)} km)
                  </td>
                </tr>
                <tr>
                  <td className="text-cell">Max FRP</td>
                  <td>{event.max_frp.toFixed(1)} MW</td>
                </tr>
                <tr>
                  <td className="text-cell">Vision model</td>
                  <td className="text-cell">{event.vision_model_architecture}</td>
                </tr>
                <tr>
                  <td className="text-cell">Source count</td>
                  <td>{event.source_count}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
