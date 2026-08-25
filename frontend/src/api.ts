import type {
  AblationResponse,
  DataQualityResponse,
  EventDetailResponse,
  EventListResponse,
  ModelPerformanceResponse,
  MlflowRun,
  TextPredictionResponse,
} from "./types";

const BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(`${BASE_URL}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!resp.ok) {
    const detail = await resp.text().catch(() => resp.statusText);
    throw new Error(`${resp.status} ${resp.statusText}: ${detail}`);
  }
  return resp.json() as Promise<T>;
}

export const api = {
  health: () => request<{ status: string; uptime_seconds: number }>("/health"),

  listEvents: (params: { label?: boolean; alertLevelMin?: number; limit?: number } = {}) => {
    const qs = new URLSearchParams();
    if (params.label !== undefined) qs.set("label", String(params.label));
    if (params.alertLevelMin !== undefined) qs.set("alert_level_min", String(params.alertLevelMin));
    qs.set("limit", String(params.limit ?? 100));
    return request<EventListResponse>(`/api/events?${qs.toString()}`);
  },

  getEvent: (eventId: string) => request<EventDetailResponse>(`/api/events/${encodeURIComponent(eventId)}`),

  predictText: (text: string) =>
    request<TextPredictionResponse>("/api/predict/text", {
      method: "POST",
      body: JSON.stringify({ text }),
    }),

  predictEventCorroboration: (payload: {
    text: string;
    event_latitude: number;
    event_longitude: number;
    event_time: string;
    post_time: string;
  }) =>
    request("/api/predict/event-corroboration", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  modelPerformance: () => request<ModelPerformanceResponse>("/api/model-performance"),

  ablation: () => request<AblationResponse>("/api/ablation"),

  mlflowRuns: (limit = 50) => request<{ mode: string; runs: MlflowRun[] }>(`/api/mlflow/runs?limit=${limit}`),

  dataQuality: () => request<DataQualityResponse>("/api/data-quality"),
};
