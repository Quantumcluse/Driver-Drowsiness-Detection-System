import { useRef, useState } from "react";
import {
  predictUpload,
  predictWindow,
  useApi,
  type DatasetInfo,
  type ModelInfo,
  type Prediction,
  type PredictResponse,
  type SignalWindow,
  type State,
  type WindowRef,
} from "../api";
import { Bars } from "../charts/Bars";
import { HeadMap, ScaleBar } from "../charts/HeadMap";
import { Waveform } from "../charts/Waveform";
import { Async, PageHead, Panel, Segmented, Select } from "../components/ui";
import { C, featureLabel, pct, signed } from "../theme";

const CHANNELS = ["Fz", "Cz", "Pz", "O1", "Oz", "O2"];
const title = (s: string) => s[0].toUpperCase() + s.slice(1);
const stateColor = (s: State) => (s === "drowsy" ? C.drowsy : C.alert);

function Preview({ index }: { index: number }) {
  const signal = useApi<SignalWindow>(`windows/${index}`);
  const [range, setRange] = useState<[number, number]>([0, 3]);
  return (
    <Async of={signal} height={240}>
      {(s) => {
        const traces = CHANNELS.map((c) => s.filtered[s.channels.indexOf(c)]);
        const gain = Math.max(...traces.map((t) => Math.max(...t) - Math.min(...t))) * 0.85;
        return (
          <>
            <Waveform
              channels={CHANNELS}
              traces={traces}
              sfreq={s.sfreq}
              color={C.ink2}
              range={range}
              onRange={setRange}
              gain={gain}
              rowHeight={36}
            />
            {range[1] - range[0] < 2.99 && (
              <button className="button" onClick={() => setRange([0, 3])}>
                Show all 3 s
              </button>
            )}
          </>
        );
      }}
    </Async>
  );
}

function ProbabilityRow(props: {
  p: Prediction;
  name: string;
  actual: State | null;
  selected: boolean;
  onSelect: () => void;
}) {
  const { p, actual } = props;
  return (
    <button className="probability" aria-pressed={props.selected} onClick={props.onSelect}>
      <span className="name">{props.name}</span>
      <span className="track" aria-hidden>
        <i className="half" />
        <i
          className="dot"
          style={{ left: `${p.p_drowsy * 100}%`, background: stateColor(p.predicted) }}
        />
      </span>
      <span className="prob">{pct(p.p_drowsy, 0)}</span>
      <span className="verdict">
        {title(p.predicted)}
        {actual && <small>{p.predicted === actual ? "✓ correct" : "✕ wrong"}</small>}
      </span>
    </button>
  );
}

function Why({ p, name, info }: { p: Prediction; name: string; info: DatasetInfo | null }) {
  const e = p.explanation;
  if (!e)
    return (
      <Panel title={`Why ${name} decided this`}>
        <p className="state">
          This model has no exact breakdown for a single prediction. Select XGBoost or logistic
          regression above to see one.
        </p>
      </Panel>
    );
  const channels = info?.channels ?? Object.keys(e.by_channel);
  const limit = Math.max(...Object.values(e.by_channel).map(Math.abs));
  return (
    <Panel
      title={`Why ${name} decided this`}
      note="Contribution of each feature, in log-odds before calibration. Right pushes towards drowsy, left towards alert."
    >
      <div className="why">
        <Bars
          label="Feature contributions"
          labelWidth={158}
          rowHeight={27}
          rows={[
            ...e.top.map((c) => ({
              id: c.feature,
              label: featureLabel(c.feature),
              value: c.value,
              color: c.value > 0 ? C.drowsy : C.alert,
            })),
            { id: "rest", label: "All other features", value: e.remaining, color: C.muted },
          ]}
          format={(v) => signed(v)}
        />
        <div>
          <HeadMap
            channels={channels}
            values={channels.map((c) => e.by_channel[c])}
            domain={[-limit, limit]}
            scale="diverging"
            size={210}
            format={(v) => `${signed(v)} log-odds`}
            label="Contribution by electrode"
          />
          <ScaleBar low="Alert" high="Drowsy" scale="diverging" />
        </div>
      </div>
    </Panel>
  );
}

function Results(props: {
  result: PredictResponse;
  name: (id: string) => string;
  focus: string;
  onFocus: (id: string) => void;
}) {
  const { result } = props;
  const total = result.predictions.length;
  const drowsy = result.predictions.filter((p) => p.predicted === "drowsy").length;
  const majority = Math.max(drowsy, total - drowsy);
  return (
    <div aria-live="polite">
      <div className="verdict-head">
        <div>
          <b>
            {majority} of {total}
          </b>
          <span>models say {drowsy * 2 > total ? "drowsy" : "alert"}</span>
        </div>
        {result.actual && (
          <div>
            <b>
              <i style={{ background: stateColor(result.actual) }} />
              {title(result.actual)}
            </b>
            <span>label in the dataset</span>
          </div>
        )}
      </div>
      <div className="prob-axis" aria-hidden>
        <span />
        <span>
          <em>Alert</em>
          <em>Drowsy</em>
        </span>
        <span>P(drowsy)</span>
        <span />
      </div>
      {result.predictions.map((p) => (
        <ProbabilityRow
          key={p.model}
          p={p}
          name={props.name(p.model)}
          actual={result.actual}
          selected={p.model === props.focus}
          onSelect={() => props.onFocus(p.model)}
        />
      ))}
      <p className="note">
        Trained on {result.predictions[0].trained_on}. The feature-based models give calibrated
        probabilities. The neural networks do not, so read their percentages as scores.
      </p>
      {result.warnings.map((w) => (
        <p key={w} className="warning">
          {w}
        </p>
      ))}
    </div>
  );
}

export function Playground() {
  const models = useApi<ModelInfo[]>("models");
  const info = useApi<DatasetInfo>("dataset");
  const windows = useApi<WindowRef[]>("windows");
  const [source, setSource] = useState<"dataset" | "upload">("dataset");
  const [subject, setSubject] = useState(9);
  const [position, setPosition] = useState(200);
  const [file, setFile] = useState<File | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [focus, setFocus] = useState("xgboost");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const request = useRef(0); // ignores answers to a request that is no longer current

  const mine = windows.data?.filter((w) => w.subject === subject) ?? [];
  const slot = Math.min(position, Math.max(0, mine.length - 1));
  const index = mine[slot]?.index ?? null;
  const ready = models.data?.filter((m) => m.ready).map((m) => m.id) ?? [];
  const canRun = !busy && ready.length > 0 && (source === "dataset" ? index !== null : !!file);

  const clear = () => {
    request.current++;
    setResult(null);
    setError(null);
    setBusy(false);
  };
  const run = async () => {
    const id = ++request.current;
    setBusy(true);
    setError(null);
    try {
      const response = await (source === "dataset"
        ? predictWindow(index!, ready)
        : predictUpload(file!, ready));
      if (id === request.current) setResult(response);
    } catch (e) {
      if (id !== request.current) return;
      setResult(null);
      setError((e as Error).message);
    } finally {
      if (id === request.current) setBusy(false);
    }
  };
  const focused = result?.predictions.find((p) => p.model === focus);
  const name = (id: string) => models.data?.find((m) => m.id === id)?.name ?? id;

  return (
    <>
      <PageHead title="Prediction">
        Classify one three-second recording with every model. This is an experimental demonstration
        on stored data. It is not a validated safety system and reads no live headset.
      </PageHead>
      <div className="grid predict">
        <Panel title="Recording">
          <Segmented
            label="Source"
            value={source}
            options={[
              { value: "dataset", label: "From the dataset" },
              { value: "upload", label: "Upload a CSV" },
            ]}
            onChange={(v) => {
              setSource(v);
              clear();
            }}
          />
          {source === "dataset" ? (
            <Async of={windows} height={300}>
              {() => (
                <>
                  <div className="controls inline">
                    <Select
                      label="Subject"
                      value={subject}
                      options={(info.data?.subjects ?? [{ subject: 9 }]).map((s) => ({
                        value: s.subject,
                        label: `S${s.subject}`,
                      }))}
                      onChange={(s) => {
                        setSubject(s);
                        clear();
                      }}
                    />
                    <label className="slider">
                      <span>
                        Window {slot + 1} of {mine.length}
                      </span>
                      <input
                        type="range"
                        min={0}
                        max={Math.max(0, mine.length - 1)}
                        value={slot}
                        onChange={(e) => {
                          setPosition(Number(e.target.value));
                          clear();
                        }}
                      />
                    </label>
                    <button
                      className="button"
                      onClick={() => {
                        setPosition(Math.floor(Math.random() * mine.length));
                        clear();
                      }}
                    >
                      Random
                    </button>
                  </div>
                  {index !== null && <Preview index={index} />}
                  <p className="note">
                    The models used here were trained without S{subject}.{" "}
                    {index !== null && (
                      <a href={`/api/windows/${index}/csv`} download>
                        Download this window as CSV
                      </a>
                    )}
                  </p>
                </>
              )}
            </Async>
          ) : (
            <div className="upload">
              <label className="drop">
                <input
                  type="file"
                  accept=".csv,text/csv"
                  onChange={(e) => {
                    setFile(e.target.files?.[0] ?? null);
                    clear();
                  }}
                />
                <b>{file ? file.name : "Choose a CSV file"}</b>
                <span>{file ? `${(file.size / 1024).toFixed(0)} KB` : "384 rows × 30 channels"}</span>
              </label>
              <p className="note">
                One row per sample at 128 Hz, one column per channel, in microvolts. A header with
                channel names lets columns be in any order.{" "}
                <a href="/api/windows/1600/csv" download>
                  Download an example
                </a>
              </p>
            </div>
          )}
          <button className="button primary" disabled={!canRun} onClick={run}>
            {busy ? "Classifying" : "Classify this recording"}
          </button>
        </Panel>
        <Panel
          title="Predictions"
          note={result ? "Select a model to see what drove its answer." : undefined}
          className="results"
        >
          {error && (
            <p className="state" role="alert">
              {error}
            </p>
          )}
          {!error && !result && (
            <p className="state">
              {busy ? "Running the models" : "Choose a recording, then classify it."}
            </p>
          )}
          {result && <Results result={result} name={name} focus={focus} onFocus={setFocus} />}
        </Panel>
      </div>
      {focused && <Why p={focused} name={name(focused.model)} info={info.data} />}
    </>
  );
}
