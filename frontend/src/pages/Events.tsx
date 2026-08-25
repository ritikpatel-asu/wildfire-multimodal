import { useEffect, useMemo, useState } from "react";
import { MapContainer, TileLayer, CircleMarker, Popup } from "react-leaflet";
import { Link, useNavigate } from "react-router-dom";
import "leaflet/dist/leaflet.css";
import { api } from "../api";
import type { FusionEvent } from "../types";
import { AlertBadge, ErrorBlock, LoadingBlock, fmtDate } from "../components/Shared";

export default function Events() {
  const [events, setEvents] = useState<FusionEvent[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [labelFilter, setLabelFilter] = useState<string>("all");
  const navigate = useNavigate();

  useEffect(() => {
    api
      .listEvents({ limit: 300 })
      .then((r) => setEvents(r.events))
      .catch((e) => setError(String(e)));
  }, []);

  const filtered = useMemo(() => {
    if (!events) return [];
    if (labelFilter === "wildfire") return events.filter((e) => e.label_is_wildfire);
    if (labelFilter === "negative") return events.filter((e) => !e.label_is_wildfire);
    if (labelFilter === "uncertain") return events.filter((e) => e.vision_uncertain);
    return events;
  }, [events, labelFilter]);

  if (error) return <ErrorBlock message={error} />;
  if (!events) return <LoadingBlock />;

  const center: [number, number] = [40.0, -120.0];

  return (
    <div>
      <div className="page-header">
        <h1>Event Intelligence</h1>
        <p>
          Real FIRMS wildfire detections (spatiotemporally clustered) alongside constructed
          negative events, each carrying synthetic corroborating social posts and vision-model
          evidence. Click a marker or row for the full evidence breakdown.
        </p>
      </div>

      <div className="filter-bar">
        <select value={labelFilter} onChange={(e) => setLabelFilter(e.target.value)}>
          <option value="all">All events ({events.length})</option>
          <option value="wildfire">Real wildfires only ({events.filter((e) => e.label_is_wildfire).length})</option>
          <option value="negative">Negative events only ({events.filter((e) => !e.label_is_wildfire).length})</option>
          <option value="uncertain">Vision-uncertain only ({events.filter((e) => e.vision_uncertain).length})</option>
        </select>
        <span className="muted">{filtered.length} shown</span>
      </div>

      <div className="two-col">
        <div className="card" style={{ padding: 0, overflow: "hidden" }}>
          <MapContainer center={center} zoom={5} style={{ height: 520, width: "100%" }}>
            <TileLayer
              attribution='&copy; OpenStreetMap contributors'
              url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
            />
            {filtered.map((e) => (
              <CircleMarker
                key={e.event_id}
                center={[e.latitude, e.longitude]}
                radius={e.label_is_wildfire ? 6 : 4}
                pathOptions={{
                  color: e.label_is_wildfire ? "#ff8a3d" : "#5eb6ff",
                  fillColor: e.label_is_wildfire ? "#ff8a3d" : "#5eb6ff",
                  fillOpacity: 0.7,
                }}
                eventHandlers={{ click: () => navigate(`/events/${e.event_id}`) }}
              >
                <Popup>
                  <div style={{ fontSize: 12 }}>
                    <strong>{e.event_id}</strong>
                    <br />
                    {e.region} — {e.label_is_wildfire ? "real wildfire" : "negative event"}
                    <br />
                    <Link to={`/events/${e.event_id}`}>View details</Link>
                  </div>
                </Popup>
              </CircleMarker>
            ))}
          </MapContainer>
        </div>

        <div className="card" style={{ maxHeight: 520, overflow: "auto" }}>
          <div className="card-title">Events ({filtered.length})</div>
          <table>
            <thead>
              <tr>
                <th>Event</th>
                <th>Start</th>
                <th>Conf.</th>
              </tr>
            </thead>
            <tbody>
              {filtered.slice(0, 100).map((e) => (
                <tr key={e.event_id} className="event-row" onClick={() => navigate(`/events/${e.event_id}`)}>
                  <td className="mono">{e.event_id}</td>
                  <td>{fmtDate(e.event_start)}</td>
                  <td>
                    <AlertBadge score={e.learned_score} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
