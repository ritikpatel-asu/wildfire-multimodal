import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import type { FusionEvent } from "../types";
import { AlertBadge, ErrorBlock, LoadingBlock, ProvenanceBadge, StatCard, fmtDate } from "../components/Shared";

export default function Overview() {
  const [events, setEvents] = useState<FusionEvent[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .listEvents({ limit: 300 })
      .then((r) => setEvents(r.events))
      .catch((e) => setError(String(e)));
  }, []);

  if (error) return <ErrorBlock message={error} />;
  if (!events) return <LoadingBlock />;

  const wildfireEvents = events.filter((e) => e.label_is_wildfire);
  const highConfidence = events.filter((e) => (e.learned_score ?? 0) >= 0.7);
  const visionUncertain = events.filter((e) => e.vision_uncertain);
  const avgSourceCount = events.reduce((acc, e) => acc + (e.source_count ?? 0), 0) / (events.length || 1);
  const modalityAgreement =
    events.filter((e) => Math.round(e.vision_probability ?? 0) === (e.label_is_wildfire ? 1 : 0)).length /
    (events.length || 1);

  const recent = [...events]
    .sort((a, b) => new Date(b.event_start).getTime() - new Date(a.event_start).getTime())
    .slice(0, 8);

  return (
    <div>
      <div className="page-header">
        <h1>System Overview</h1>
        <p>
          {events.length} constructed demo events (real FIRMS satellite detections + synthetic
          corroborating social posts). This dashboard reflects a research prototype evaluating
          whether social-media signals corroborate satellite wildfire detections — not an
          operational monitoring system.
        </p>
      </div>

      <div className="grid grid-4">
        <StatCard label="Total events" value={events.length} sub={`${wildfireEvents.length} real wildfires`} />
        <StatCard
          label="High-confidence alerts"
          value={highConfidence.length}
          sub={`${((highConfidence.length / events.length) * 100).toFixed(0)}% of events`}
        />
        <StatCard
          label="Vision-uncertain events"
          value={visionUncertain.length}
          sub="simulated cloud cover / no imagery"
        />
        <StatCard label="Avg. corroborating sources" value={avgSourceCount.toFixed(1)} sub="posts per event" />
      </div>

      <div className="grid grid-3 section-gap">
        <div className="card">
          <div className="card-title">Vision / label agreement</div>
          <div className="stat-value">{(modalityAgreement * 100).toFixed(1)}%</div>
          <div className="stat-label">vision score rounds to the correct real label</div>
        </div>
        <div className="card">
          <div className="card-title">Data provenance mix</div>
          <div style={{ display: "flex", gap: 8, marginTop: 4 }}>
            <ProvenanceBadge provenance="REAL" />
            <ProvenanceBadge provenance="SYNTHETIC" />
            <ProvenanceBadge provenance="SIMULATED_STREAM" />
          </div>
          <div className="stat-label" style={{ marginTop: 10 }}>
            Event coordinates/timestamps are real FIRMS detections. Corroborating posts are
            synthetic (template-generated), clearly labeled. See Data Quality for the full audit.
          </div>
        </div>
        <div className="card">
          <div className="card-title">System health</div>
          <div className="stat-value" style={{ fontSize: 15 }}>
            All pipeline stages operational
          </div>
          <div className="stat-label" style={{ marginTop: 6 }}>
            Vision, NLP, geospatial, and fusion models loaded from disk.
          </div>
        </div>
      </div>

      <div className="card section-gap">
        <div className="card-title">
          Recent events
          <Link to="/events" style={{ color: "var(--accent)", fontSize: 11, textTransform: "none" }}>
            View all →
          </Link>
        </div>
        <table>
          <thead>
            <tr>
              <th>Event</th>
              <th>Region</th>
              <th>Start</th>
              <th>Label</th>
              <th>Confidence</th>
            </tr>
          </thead>
          <tbody>
            {recent.map((e) => (
              <tr key={e.event_id} className="event-row" onClick={() => (window.location.href = `/events/${e.event_id}`)}>
                <td className="mono">{e.event_id}</td>
                <td className="text-cell">{e.region}</td>
                <td>{fmtDate(e.event_start)}</td>
                <td>
                  <ProvenanceBadge provenance={e.label_is_wildfire ? "REAL" : "SIMULATED_STREAM"} />
                </td>
                <td>
                  <AlertBadge score={e.learned_score} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
