import { useEffect, useMemo, useState } from "react";
import {
  useApi,
  type DatasetInfo,
  type SignalWindow,
  type State,
  type WindowRef,
} from "../api";
import { HeadMap, ScaleBar } from "../charts/HeadMap";
import { LineChart } from "../charts/LineChart";
import { Waveform } from "../charts/Waveform";
import { Async, Legend, PageHead, Panel, Segmented, Select } from "../components/ui";
import { C, pct } from "../theme";

const PRESETS: Record<string, string[]> = {
  Midline: ["Fz", "FCz", "Cz", "CPz", "Pz", "Oz"],
  Frontal: ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"],
  Occipital: ["T5", "P3", "Pz", "P4", "T6", "O1", "Oz", "O2"],
};
const DURATION = 3;
const title = (s: string) => s[0].toUpperCase() + s.slice(1);

export function Signals() {
  const info = useApi<DatasetInfo>("dataset");
  const [subject, setSubject] = useState(5);
  const [state, setState] = useState<State>("drowsy");
  const [position, setPosition] = useState(24);
  const [band, setBand] = useState("broadband");
  const [reference, setReference] = useState<"none" | "car">("none");
  const [overlay, setOverlay] = useState(true);
  const [range, setRange] = useState<[number, number]>([0, DURATION]);
  const [picked, setPicked] = useState(() => new Set(PRESETS.Midline.concat("O1", "O2")));

  const list = useApi<WindowRef[]>(`windows?subject=${subject}&state=${state}`);
  const count = list.data?.length ?? 0;
  const ready = !list.loading && count > 0;
  const slot = Math.min(position, Math.max(0, count - 1));
  const index = ready ? list.data![slot].index : null;
  const limits = info.data?.bands[band] ?? [1, 45];
  const signal = useApi<SignalWindow>(
    index === null
      ? null
      : `windows/${index}?low=${limits[0]}&high=${limits[1]}&reference=${reference}`,
  );
  useEffect(() => setRange([0, DURATION]), [index]);

  const channels = useMemo(
    () => (info.data?.channels ?? []).filter((c) => picked.has(c)),
    [info.data, picked],
  );
  const toggle = (c: string) =>
    setPicked((prev) => {
      const next = new Set(prev);
      if (next.has(c)) next.delete(c);
      else next.add(c);
      return next.size ? next : prev;
    });
  const shift = (direction: number) =>
    setRange(([a, b]) => {
      const span = b - a;
      const start = Math.min(DURATION - span, Math.max(0, a + direction * span * 0.5));
      return [start, start + span];
    });
  const zoomed = range[1] - range[0] < DURATION - 0.01;
  const shown = band === "broadband" ? "alpha" : band;
  const color = state === "alert" ? C.alert : C.drowsy;

  return (
    <>
      <PageHead title="Signal explorer">
        Recordings from the dataset, as the models receive them. Each window is the three seconds
        before the car began to drift.
      </PageHead>
      <div className="controls">
        <Select
          label="Subject"
          value={subject}
          options={(info.data?.subjects ?? [{ subject: 5 }]).map((s) => ({
            value: s.subject,
            label: `S${s.subject}`,
          }))}
          onChange={setSubject}
        />
        <Segmented
          label="State"
          value={state}
          options={[
            { value: "alert", label: "Alert" },
            { value: "drowsy", label: "Drowsy" },
          ]}
          onChange={setState}
        />
        <div className="stepper" role="group" aria-label="Window">
          <span>Window</span>
          <div>
            <button aria-label="Previous window" disabled={!ready || slot === 0} onClick={() => setPosition(slot - 1)}>
              ‹
            </button>
            <output>{count ? `${slot + 1} of ${count}` : "–"}</output>
            <button aria-label="Next window" disabled={!ready || slot >= count - 1} onClick={() => setPosition(slot + 1)}>
              ›
            </button>
          </div>
        </div>
        <Segmented
          label="Band filter"
          value={band}
          options={[
            { value: "broadband", label: "1–45 Hz", title: "The configured model input" },
            ...Object.entries(info.data?.bands ?? {}).map(([b, [lo, hi]]) => ({
              value: b,
              label: title(b),
              title: `${lo}–${hi} Hz`,
            })),
          ]}
          onChange={setBand}
        />
        <Segmented
          label="Reference"
          value={reference}
          options={[
            { value: "none", label: "As recorded" },
            { value: "car", label: "Average", title: "Subtract the mean of all channels" },
          ]}
          onChange={setReference}
        />
      </div>
      <Async of={list.error ? { ...signal, error: list.error, loading: false, retry: list.retry } : signal} height={560}>
        {(s) => {
          const rows = channels.map((c) => s.channels.indexOf(c));
          const traces = rows.map((r) => s.filtered[r]);
          const peaks = traces
            .concat(overlay ? rows.map((r) => s.raw[r]) : [])
            .map((t) => Math.max(...t) - Math.min(...t))
            .sort((a, b) => a - b);
          const gain = Math.max(10, peaks[Math.floor(peaks.length * 0.75)] * 0.95);
          const share = s.band_share[shown];
          const mean = (key: "psd_db", i: number) =>
            rows.reduce((sum, r) => sum + s[key][r][i], 0) / rows.length;
          return (
            <div className="grid signals">
              <Panel
                title={`Subject ${s.subject}, ${s.state}`}
                note={`Dataset window ${s.index} · ${s.sfreq} Hz · ${range[0].toFixed(2)}–${range[1].toFixed(2)} s · one row spans ${Math.round(gain)} µV`}
                actions={
                  <div className="button-row">
                    <label className="check">
                      <input type="checkbox" checked={overlay} onChange={(e) => setOverlay(e.target.checked)} />
                      Show original
                    </label>
                    <button className="button" disabled={!zoomed || range[0] <= 0.001} onClick={() => shift(-1)}>
                      Earlier
                    </button>
                    <button
                      className="button"
                      disabled={!zoomed || range[1] >= DURATION - 0.001}
                      onClick={() => shift(1)}
                    >
                      Later
                    </button>
                    <button
                      className="button"
                      onClick={() =>
                        zoomed ? setRange([0, DURATION]) : setRange([0, 1])
                      }
                    >
                      {zoomed ? "Show all 3 s" : "Zoom to 1 s"}
                    </button>
                  </div>
                }
              >
                <Waveform
                  channels={channels}
                  traces={traces}
                  overlay={overlay ? rows.map((r) => s.raw[r]) : undefined}
                  sfreq={s.sfreq}
                  color={color}
                  range={range}
                  onRange={setRange}
                  gain={gain}
                  rowHeight={Math.round(Math.min(120, Math.max(24, 680 / channels.length)))}
                />
                <Legend
                  items={[
                    { label: "Filtered", color },
                    ...(overlay ? [{ label: "Original", color: C.muted }] : []),
                  ]}
                />
              </Panel>
              <div className="stack">
                <Panel
                  title={`${title(shown)} share of power`}
                  note="Select electrodes to choose the traces shown."
                >
                  <div className="center">
                    <HeadMap
                      channels={s.channels}
                      values={share}
                      domain={[0, Math.max(0.3, ...share)]}
                      size={272}
                      labels
                      selected={picked}
                      onToggle={toggle}
                      format={(v) => pct(v, 0)}
                      label={`${shown} share of power by electrode`}
                    />
                  </div>
                  <ScaleBar low="0%" high={pct(Math.max(0.3, ...share), 0)} scale="sequential" />
                  <div className="button-row center">
                    {Object.entries(PRESETS).map(([name, set]) => (
                      <button key={name} className="button" onClick={() => setPicked(new Set(set))}>
                        {name}
                      </button>
                    ))}
                    <button className="button" onClick={() => setPicked(new Set(s.channels))}>
                      All 30
                    </button>
                  </div>
                </Panel>
                <Panel
                  title="Power spectrum"
                  note={`Mean of the ${channels.length} selected channel${channels.length === 1 ? "" : "s"}`}
                >
                  <LineChart
                    label="Power spectral density"
                    height={210}
                    series={[
                      {
                        id: "psd",
                        label: s.state,
                        color,
                        x: s.psd_freqs,
                        y: s.psd_freqs.map((_, i) => mean("psd_db", i)),
                      },
                    ]}
                    xDomain={[1, 45]}
                    yDomain={[
                      Math.floor(Math.min(...s.psd_freqs.map((_, i) => mean("psd_db", i))) / 5) * 5,
                      Math.ceil(Math.max(...s.psd_freqs.map((_, i) => mean("psd_db", i))) / 5) * 5,
                    ]}
                    xTicks={[4, 8, 12, 20, 30, 45]}
                    xLabel="Frequency, Hz"
                    yLabel="Power, dB"
                    formatX={(v) => `${v.toFixed(0)}`}
                    formatY={(v) => `${v.toFixed(1)} dB`}
                    tickY={(v) => String(v)}
                    regions={Object.entries(info.data?.bands ?? {}).map(([b, r]) => ({
                      label: { delta: "δ", theta: "θ", alpha: "α", beta: "β", gamma: "γ" }[b] ?? b,
                      range: r,
                      active: b === band,
                    }))}
                  />
                </Panel>
              </div>
            </div>
          );
        }}
      </Async>
    </>
  );
}
