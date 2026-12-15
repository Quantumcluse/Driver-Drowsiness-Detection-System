import { useCallback, useEffect, useState } from "react";

export type State = "alert" | "drowsy";
export type Metrics = Record<
  | "accuracy"
  | "precision"
  | "recall"
  | "specificity"
  | "macro_f1"
  | "roc_auc"
  | "pr_auc"
  | "brier"
  | "ece",
  number
>;
export interface ModelInfo {
  id: string;
  name: string;
  family: "classical" | "deep";
  summary: string;
  input: string;
  calibrated: boolean;
  parameters: number | null;
  explanations: boolean;
  ready: boolean;
}
export interface Protocol {
  id: string;
  name: string;
  short: string;
  subject_independent: boolean;
  description: string;
}
export interface SubjectAccuracy {
  mean: number;
  std: number;
  min: number;
  max: number;
}
export interface ExperimentSummary {
  protocol: string;
  model: string;
  repeats: number;
  metrics: Metrics;
  ci95: Record<"accuracy" | "macro_f1" | "roc_auc", [number, number]>;
  subject_accuracy: SubjectAccuracy;
  fit_seconds: number;
  predict_ms_per_window: number;
  created: string;
  config_hash: string;
  git_commit: string | null;
}
export interface Fold {
  repeat: number;
  fold: number;
  test_subjects: number[];
  n_train: number;
  n_test: number;
  accuracy: number;
  fit_seconds: number;
  best_params?: Record<string, string | number>;
  best_epoch?: number;
  epochs_run?: number;
}
export interface Experiment {
  protocol: string;
  model: string;
  repeats: number;
  metrics: Metrics;
  ci95: ExperimentSummary["ci95"];
  subject_accuracy: SubjectAccuracy;
  repeat_accuracy: number[];
  confusion: [[number, number], [number, number]];
  curves: {
    roc: { fpr: number[]; tpr: number[] };
    pr: { recall: number[]; precision: number[] };
    reliability: { predicted: number; observed: number; count: number }[];
  };
  per_subject: { subject: number; windows: number; accuracy: number; roc_auc: number }[];
  folds: Fold[];
  provenance: {
    created: string;
    config_hash: string;
    git_commit: string | null;
    python: string;
    packages: Record<string, string>;
  };
  config: { seed: number; models: Record<string, unknown> } & Record<string, unknown>;
}
export interface DatasetInfo {
  name: string;
  author: string;
  url: string;
  source_study: string;
  windows: number;
  channels: string[];
  sfreq: number;
  samples_per_window: number;
  subjects: { subject: number; alert: number; drowsy: number }[];
  bands: Record<string, [number, number]>;
  limitations: string[];
}
export interface Contrast {
  channels: string[];
  bands: { band: string; range: [number, number]; difference: number[]; p_value: number[] }[];
  psd: { freqs: number[]; alert: number[][]; drowsy: number[][] };
}
export interface SignalWindow {
  index: number;
  subject: number;
  state: State;
  sfreq: number;
  channels: string[];
  raw: number[][];
  filtered: number[][];
  psd_freqs: number[];
  psd_db: number[][];
  band_db: Record<string, number[]>;
  band_share: Record<string, number[]>;
}
export interface WindowRef {
  index: number;
  subject: number;
  state: State;
}
export interface FeatureRow {
  feature: string;
  importance: number;
  direction?: number;
  points?: [number, number][];
}
export interface Explanation {
  model: string;
  swap: {
    bands: { band: string; mean: number; std: number }[];
    channels: { channel: string; mean: number; std: number }[];
  };
  features: {
    method: string;
    signed: boolean;
    top: FeatureRow[];
    by_channel: { name: string; share: number }[];
    by_type: { name: string; share: number }[];
  } | null;
}
export interface Prediction {
  model: string;
  trained_on: string;
  p_drowsy: number;
  predicted: State;
  calibrated: boolean;
  explanation: {
    baseline: number;
    top: { feature: string; value: number }[];
    by_channel: Record<string, number>;
    remaining: number;
  } | null;
}
export interface PredictResponse {
  source: "dataset" | "upload";
  window: number | null;
  subject: number | null;
  actual: State | null;
  predictions: Prediction[];
  warnings: string[];
}
export interface Comparison {
  test: string;
  reference_model: string;
  versus_best: {
    model: string;
    mean_difference: number;
    subjects_better: number;
    p_value: number;
    p_holm: number;
  }[];
  leakage_gap: {
    model: string;
    window_kfold: number;
    loso: number;
    gap: number;
    p_value: number;
    p_holm: number;
  }[];
}
export interface Ablation {
  note: string;
  variants: {
    id: string;
    label: string;
    n_features: number;
    models: Record<
      string,
      { accuracy_mean: number; accuracy_std: number; auc_mean: number; auc_std: number }
    >;
  }[];
}
export interface Legacy {
  split: { n_train: number; n_test: number; seed: number; subjects_in_both: number };
  models: Record<
    string,
    {
      published_accuracy: number;
      holdout_accuracy: number;
      loso_accuracy_mean: number;
      loso_accuracy_std: number;
      loso_accuracy_per_subject: number[];
    }
  >;
  xgboost_20_random_splits: { mean: number; std: number; min: number; max: number };
  subject_identification: { accuracy: number; majority_baseline: number };
}

async function parse<T>(response: Response): Promise<T> {
  if (response.ok) return response.json() as Promise<T>;
  const body = await response.json().catch(() => null);
  const detail = body?.detail;
  const message = Array.isArray(detail) ? detail.map((d) => d.msg).join("; ") : detail;
  // The dev proxy answers 500 with no body when the API process is down.
  throw new Error(message ?? "The API is not responding. Start it with `drowsiness serve`.");
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, init);
  } catch {
    throw new Error("The API is not responding. Start it with `drowsiness serve`.");
  }
  return parse<T>(response);
}

const cache = new Map<string, Promise<unknown>>();

export function get<T>(path: string): Promise<T> {
  const hit = cache.get(path);
  if (hit) return hit as Promise<T>;
  const promise = request<T>(`/api/${path}`);
  cache.set(path, promise);
  promise.catch(() => cache.delete(path));
  return promise;
}

export interface Loadable<T> {
  data: T | null;
  error: string | null;
  loading: boolean;
  retry: () => void;
}

/** Loads a GET endpoint. While a new path loads, the previous data stays visible. */
export function useApi<T>(path: string | null): Loadable<T> {
  const [state, setState] = useState<{ data: T | null; error: string | null; path: string | null }>(
    { data: null, error: null, path: null },
  );
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    if (path === null) return;
    let live = true;
    get<T>(path).then(
      (data) => live && setState({ data, error: null, path }),
      (e: Error) => live && setState({ data: null, error: e.message, path }),
    );
    return () => {
      live = false;
    };
  }, [path, attempt]);
  const retry = useCallback(() => {
    setState({ data: null, error: null, path: null });
    setAttempt((n) => n + 1);
  }, []);
  return { data: state.data, error: state.error, loading: state.path !== path, retry };
}

export const predictWindow = (window: number, models: string[]) =>
  request<PredictResponse>("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ window, models }),
  });

export function predictUpload(file: File, models: string[]) {
  const body = new FormData();
  body.append("file", file);
  const query = new URLSearchParams(models.map((m) => ["models", m]));
  return request<PredictResponse>(`/api/predict/upload?${query}`, { method: "POST", body });
}
