import { useEffect, useState } from "react";
import { api } from "../api";
import type { DataQualityResponse } from "../types";
import { ErrorBlock, LoadingBlock, StatCard } from "../components/Shared";

export default function DataQuality() {
  const [data, setData] = useState<DataQualityResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.dataQuality().then(setData).catch((e) => setError(String(e)));
  }, []);

  if (error) return <ErrorBlock message={error} />;
  if (!data) return <LoadingBlock />;

  const vq = data.vision_quality as Record<string, unknown>;
  const leakage = data.vision_leakage_audit as Record<string, unknown>;
  const exactDupCoords = (leakage.exact_duplicate_coords_across_splits ?? null) as Record<string, number> | null;
  const nearDupPairs = (leakage.near_duplicate_pairs_count ?? {}) as Record<string, number>;

  return (
    <div>
      <div className="page-header">
        <h1>Data Quality</h1>
        <p>
          Machine-readable data-quality and leakage-audit reports produced by the offline
          pipeline (scripts/run_vision_data_quality.py, scripts/check_vision_leakage.py).
        </p>
      </div>

      <div className="card">
        <div className="card-title">Vision dataset integrity</div>
        <div className="grid grid-4">
          <StatCard label="Images checked" value={String(vq.n_images_checked ?? "—")} />
          <StatCard label="Corrupted files found" value={String(vq.n_corrupted ?? "—")} />
          <StatCard label="Exact duplicate groups" value={String(vq.n_exact_duplicate_groups ?? "—")} />
          <StatCard label="Files in duplicate groups" value={String(vq.n_files_involved_in_duplicates ?? "—")} />
        </div>
        <div className="callout section-gap">
          Corrupted files are excluded from training automatically (see
          src/vision/dataset.py::exclude_corrupted). All tiles were confirmed to be a uniform
          350×350 resolution.
        </div>
      </div>

      <div className="card section-gap">
        <div className="card-title">Geographic leakage audit (pre-fix)</div>
        <p className="muted" style={{ fontSize: 12.5, margin: "0 0 12px" }}>
          The Kaggle-provided train/valid/test folders were audited for spatial near-duplicate
          leakage before being used. Near-duplicate counts below are from the{" "}
          <em>original, unfixed</em> split — this is why the project rebuilds splits via
          geographic block partitioning (src/etl/build_vision_splits.py) instead of trusting the
          shipped folders.
        </p>
        <table>
          <thead>
            <tr>
              <th>Split pair</th>
              <th>Exact duplicate coords</th>
              <th>Near-duplicate pairs (&lt;~1km)</th>
            </tr>
          </thead>
          <tbody>
            {exactDupCoords &&
              Object.entries(exactDupCoords).map(([pair, val]) => (
                <tr key={pair}>
                  <td className="text-cell">{pair.replaceAll("_", " ")}</td>
                  <td>{val}</td>
                  <td>{nearDupPairs[pair] ?? "—"}</td>
                </tr>
              ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
