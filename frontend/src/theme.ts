/** Categorical hues were checked for colour-vision separation on the panel surface. */
export const C = {
  surface: "#171b1d",
  line: "#2b3235",
  axis: "#465054",
  ink: "#eceae4",
  ink2: "#a7aeac",
  ink3: "#87908e",
  accent: "#2aa893",
  alert: "#2aa893",
  drowsy: "#c98500",
  muted: "#5d6866",
} as const;

export const MODEL_COLOR: Record<string, string> = {
  logistic_regression: "#2aa893",
  svm_rbf: "#c98500",
  random_forest: "#3987e5",
  xgboost: "#d55181",
  cnn1d: "#008300",
  cnn_lstm: "#9085e9",
  eegnet: "#e66767",
};

/** Schematic 10-20 positions: x to the right, y to the front, head radius 1. */
const ring = (deg: number): [number, number] => [
  0.84 * Math.cos((deg * Math.PI) / 180),
  0.84 * Math.sin((deg * Math.PI) / 180),
];
export const ELECTRODES: Record<string, [number, number]> = {
  Fp1: ring(108), Fp2: ring(72), F7: ring(144), F8: ring(36), FT7: ring(162), FT8: ring(18),
  T3: ring(180), T4: ring(0), TP7: ring(198), TP8: ring(-18), T5: ring(216), T6: ring(-36),
  O1: ring(252), Oz: ring(270), O2: ring(-72),
  Fz: [0, 0.44], FCz: [0, 0.22], Cz: [0, 0], CPz: [0, -0.22], Pz: [0, -0.44],
  F3: [-0.36, 0.47], F4: [0.36, 0.47], FC3: [-0.4, 0.235], FC4: [0.4, 0.235],
  C3: [-0.42, 0], C4: [0.42, 0], CP3: [-0.4, -0.235], CP4: [0.4, -0.235],
  P3: [-0.36, -0.47], P4: [0.36, -0.47],
};

type RGB = [number, number, number];
const hex = (h: string): RGB => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)) as RGB;
const mix = (a: RGB, b: RGB, t: number) =>
  `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(",")})`;
function ramp(stops: string[]) {
  const rgb = stops.map(hex);
  return (t: number) => {
    const x = Math.min(1, Math.max(0, t)) * (rgb.length - 1);
    const i = Math.min(rgb.length - 2, Math.floor(x));
    return mix(rgb[i], rgb[i + 1], x - i);
  };
}
/** Magnitude: one hue, dark to light. */
export const sequential = ramp(["#1f2a2b", "#1f5f57", "#2aa893", "#a8e6d8"]);
const diverge = ramp(["#5fd3bf", "#1f7f70", "#2b3032", "#946200", "#f0b340"]);
/** Polarity: -1 leans alert (teal), +1 leans drowsy (amber). */
export const diverging = (v: number) => diverge((v + 1) / 2);

export const pct = (v: number, digits = 1) => `${(v * 100).toFixed(digits)}%`;
export const signed = (v: number, digits = 2) =>
  `${v < 0 ? "−" : "+"}${Math.abs(v).toFixed(digits)}`;
export const pValue = (p: number) => (p < 0.001 ? "< 0.001" : p.toFixed(3));

const KIND: Record<string, string> = {
  slow_fast_ratio: "slow/fast ratio",
  spectral_entropy: "spectral entropy",
  hjorth_mobility: "Hjorth mobility",
  hjorth_complexity: "Hjorth complexity",
  kurtosis: "kurtosis",
};
export function featureKind(kind: string) {
  if (kind.startsWith("log_")) return `${kind.slice(4)} power`;
  if (kind.startsWith("rel_")) return `${kind.slice(4)} share`;
  return KIND[kind] ?? kind;
}
export function featureLabel(feature: string) {
  const [channel, kind] = feature.split("|");
  return `${channel} ${featureKind(kind)}`;
}
