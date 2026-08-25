import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import type { AblationRow, ModelPerformanceResponse } from "../types";
import { ErrorBlock, LoadingBlock, StatCard } from "../components/Shared";

function metricCard(label: string, value: number | undefined) {
  return <StatCard label={label} value={value !== undefined ? value.toFixed(4) : "—"} />;
}

export default function Performance() {
  const [perf, setPerf] = useState<ModelPerformanceResponse | null>(null);
  const [ablation, setAblation] = useState<AblationRow[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([api.modelPerformance(), api.ablation().catch(() => ({ mode: "", results: [] }))])
      .then(([p, a]) => {
        setPerf(p);
        setAblation(a.results);
      })
      .catch((e) => setError(String(e)));
  }, []);

  if (error) return <ErrorBlock message={error} />;
  if (!perf || !ablation) return <LoadingBlock />;

  const allEventsAblation = ablation.filter((r) => r.subset === "all_events");
  const uncertainAblation = ablation.filter((r) => r.subset === "vision_uncertain_only");

  const chartData = allEventsAblation.map((r) => {
    const uncertainRow = uncertainAblation.find((u) => u.experiment === r.experiment);
    return {
      name: r.experiment.replaceAll("_", "+"),
      "All events": Number(r.roc_auc.toFixed(3)),
      "Vision-uncertain only": uncertainRow ? Number(uncertainRow.roc_auc.toFixed(3)) : 0,
    };
  });

  return (
    <div>
      <div className="page-header">
        <h1>Model Performance</h1>
        <p>
          Metrics from the most recent MLflow run per track. All numbers below come from actual
          executed training/evaluation runs on the leakage-audited splits — see docs/experiments.md
          for the full methodology.
        </p>
      </div>

      <div className="card">
        <div className="card-title">Vision — {perf.vision?.params.architecture ?? "n/a"} (satellite tile classification)</div>
        <div className="grid grid-4">
          {metricCard("Test ROC-AUC", perf.vision?.metrics.test_roc_auc)}
          {metricCard("Test PR-AUC", perf.vision?.metrics.test_pr_auc)}
          {metricCard("Test F1", perf.vision?.metrics.test_f1)}
          {metricCard("Test Accuracy", perf.vision?.metrics.test_accuracy)}
        </div>
      </div>

      <div className="card section-gap">
        <div className="card-title">NLP — DistilBERT (wildfire relevance / context classification)</div>
        <div className="grid grid-4">
          {metricCard("Test Macro F1", perf.nlp?.metrics.test_macro_f1)}
          {metricCard("Test Weighted F1", perf.nlp?.metrics.test_weighted_f1)}
          {metricCard("Test Accuracy", perf.nlp?.metrics.test_accuracy)}
          {metricCard("Test Loss", perf.nlp?.metrics.test_loss)}
        </div>
      </div>

      <div className="card section-gap">
        <div className="card-title">Event Fusion — baseline vs. learned</div>
        <div className="grid grid-4">
          {metricCard("Baseline ROC-AUC", perf.fusion?.metrics.baseline_test_roc_auc)}
          {metricCard("Learned ROC-AUC", perf.fusion?.metrics.learned_test_roc_auc)}
          {metricCard("Baseline F1", perf.fusion?.metrics.baseline_test_f1)}
          {metricCard("Learned F1", perf.fusion?.metrics.learned_test_f1)}
        </div>
      </div>

      <div className="card section-gap">
        <div className="card-title">Ablation study — does fusion help, and when?</div>
        <p className="muted" style={{ margin: "0 0 16px", fontSize: 12.5, lineHeight: 1.5 }}>
          ROC-AUC by feature subset, on the full test set vs. the subset where vision evidence is
          simulated as uncertain (cloud cover / no imagery). Vision alone collapses toward random
          on the uncertain subset — this is the direct test of the project's research question.
        </p>
        <ResponsiveContainer width="100%" height={320}>
          <BarChart data={chartData} margin={{ top: 4, right: 8, left: -8, bottom: 4 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#262e3a" />
            <XAxis dataKey="name" tick={{ fill: "#7c8797", fontSize: 11 }} angle={-20} textAnchor="end" height={70} />
            <YAxis domain={[0, 1]} tick={{ fill: "#7c8797", fontSize: 11 }} />
            <Tooltip contentStyle={{ background: "#161b24", border: "1px solid #262e3a", fontSize: 12 }} />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            <Bar dataKey="All events" fill="#5eb6ff" radius={[3, 3, 0, 0]} />
            <Bar dataKey="Vision-uncertain only" fill="#ff8a3d" radius={[3, 3, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>

        <table style={{ marginTop: 16 }}>
          <thead>
            <tr>
              <th>Experiment</th>
              <th>Subset</th>
              <th>ROC-AUC</th>
              <th>PR-AUC</th>
              <th>F1</th>
              <th>Accuracy</th>
            </tr>
          </thead>
          <tbody>
            {ablation.map((r, i) => (
              <tr key={i}>
                <td className="text-cell">{r.experiment.replaceAll("_", " + ")}</td>
                <td className="text-cell muted">{r.subset.replaceAll("_", " ")}</td>
                <td>{r.roc_auc.toFixed(3)}</td>
                <td>{r.pr_auc.toFixed(3)}</td>
                <td>{r.f1.toFixed(3)}</td>
                <td>{r.accuracy.toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
