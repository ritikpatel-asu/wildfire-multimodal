export function ProvenanceBadge({ provenance }: { provenance: string }) {
  const cls =
    provenance === "REAL" ? "badge-real" : provenance === "SYNTHETIC" ? "badge-synthetic" : "badge-simulated";
  return <span className={`badge ${cls}`}>{provenance}</span>;
}

export function AlertBadge({ score }: { score: number | null | undefined }) {
  if (score === null || score === undefined) return <span className="badge badge-low">n/a</span>;
  const level = score >= 0.7 ? "high" : score >= 0.4 ? "medium" : "low";
  return <span className={`badge badge-${level}`}>{level}</span>;
}

export function Meter({ value, color }: { value: number | null | undefined; color?: string }) {
  const v = value === null || value === undefined ? 0 : Math.max(0, Math.min(1, value));
  return (
    <div className="meter">
      <div
        className="meter-fill"
        style={{
          width: `${(v * 100).toFixed(1)}%`,
          background: color ?? (v >= 0.7 ? "var(--danger)" : v >= 0.4 ? "var(--warn)" : "var(--ok)"),
        }}
      />
    </div>
  );
}

export function EvidenceRow({ label, value }: { label: string; value: number | null | undefined }) {
  return (
    <div className="evidence-row">
      <div className="evidence-label">{label}</div>
      <Meter value={value} />
      <div className="evidence-value">{value === null || value === undefined ? "—" : value.toFixed(2)}</div>
    </div>
  );
}

export function StatCard({
  label,
  value,
  sub,
}: {
  label: string;
  value: string | number;
  sub?: string;
}) {
  return (
    <div className="card stat">
      <div className="stat-value">{value}</div>
      <div className="stat-label">{label}</div>
      {sub && <div className="stat-delta">{sub}</div>}
    </div>
  );
}

export function LoadingBlock({ label = "Loading..." }: { label?: string }) {
  return <div className="empty-state">{label}</div>;
}

export function ErrorBlock({ message }: { message: string }) {
  return (
    <div className="empty-state" style={{ color: "var(--danger)" }}>
      {message}
    </div>
  );
}

export function fmtDate(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  return d.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}
