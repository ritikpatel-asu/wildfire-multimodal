import { useEffect, useState } from "react";
import { api } from "../api";
import type { MlflowRun } from "../types";
import { ErrorBlock, LoadingBlock, fmtDate } from "../components/Shared";

export default function Experiments() {
  const [runs, setRuns] = useState<MlflowRun[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .mlflowRuns(50)
      .then((r) => setRuns(r.runs))
      .catch((e) => setError(String(e)));
  }, []);

  if (error) return <ErrorBlock message={error} />;
  if (!runs) return <LoadingBlock />;

  return (
    <div>
      <div className="page-header">
        <h1>Experiment Tracking</h1>
        <p>Live view of MLflow runs across all three training experiments (vision, NLP, fusion).</p>
      </div>

      <div className="card">
        <table>
          <thead>
            <tr>
              <th>Experiment</th>
              <th>Run</th>
              <th>Status</th>
              <th>Started</th>
              <th>Key metric</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((r) => {
              const keyMetric =
                r.metrics.test_roc_auc ?? r.metrics.test_macro_f1 ?? r.metrics.learned_test_roc_auc ?? r.metrics.val_roc_auc;
              return (
                <tr key={r.run_id}>
                  <td className="text-cell">{r.experiment_name}</td>
                  <td className="mono">{r.run_name}</td>
                  <td>
                    <span
                      className={`badge ${r.status === "FINISHED" ? "badge-low" : "badge-medium"}`}
                    >
                      {r.status}
                    </span>
                  </td>
                  <td>{fmtDate(new Date(r.start_time).toISOString())}</td>
                  <td>{keyMetric !== undefined ? keyMetric.toFixed(4) : "—"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
