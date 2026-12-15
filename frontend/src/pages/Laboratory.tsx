import { useEffect, useState } from "react";
import {
  get,
  useApi,
  type Experiment,
  type ExperimentSummary,
  type Metrics,
  type ModelInfo,
  type Protocol,
} from "../api";
import { Confusion, SubjectGrid } from "../charts/Evaluation";
import { LineChart } from "../charts/LineChart";
import { Async, Legend, PageHead, Panel, Segmented } from "../components/ui";
import { MODEL_COLOR, pct } from "../theme";

const MAX = 4;
const COLUMNS: { key: keyof Metrics; label: string; title: string; percent?: boolean }[] = [
  { key: "accuracy", label: "Accuracy", title: "Share of windows classified correctly", percent: true },
  { key: "precision", label: "Precision", title: "Of windows called drowsy, the share that were", percent: true },
  { key: "recall", label: "Recall", title: "Of drowsy windows, the share that were found", percent: true },
  { key: "macro_f1", label: "Macro F1", title: "Mean F1 of both classes" },
  { key: "roc_auc", label: "ROC-AUC", title: "Ranking quality, independent of the 0.5 threshold" },
  { key: "pr_auc", label: "PR-AUC", title: "Average precision for the drowsy class" },
  { key: "ece", label: "ECE", title: "Expected calibration error. Lower is better" },
];
type Curve = "roc" | "pr" | "reliability";
const CURVES: Record<Curve, { title: string; x: string; y: string; note: string }> = {
  roc: {
    title: "ROC curves",
    x: "False alarm rate",
    y: "Drowsy windows found",
    note: "Further towards the top left is better.",
  },
  pr: {
    title: "Precision and recall",
    x: "Recall",
    y: "Precision",
    note: "Half of all windows here are drowsy. On the road precision would be lower.",
  },
  reliability: {
    title: "Calibration",
    x: "Predicted probability of drowsy",
    y: "Observed share drowsy",
    note: "On the diagonal, a stated 70% means drowsy 70% of the time.",
  },
};

function useDetails(protocol: string, models: string[]) {
  const [details, setDetails] = useState<Experiment[]>([]);
  const [error, setError] = useState<string | null>(null);
  const key = models.join(",");
  useEffect(() => {
    let live = true;
    const requests = key.split(",").map((m) => get<Experiment>(`experiments/${protocol}/${m}`));
    Promise.all(requests).then(
      (d) => {
        if (!live) return;
        setDetails(d);
        setError(null);
      },
      (e: Error) => live && setError(e.message),
    );
    return () => {
      live = false;
    };
  }, [protocol, key]);
  return { details, error };
}

function curvePoints(d: Experiment, curve: Curve): [number[], number[]] {
  const c = d.curves;
  if (curve === "roc") return [c.roc.fpr, c.roc.tpr];
  if (curve === "pr") return [c.pr.recall, c.pr.precision];
  return [c.reliability.map((r) => r.predicted), c.reliability.map((r) => r.observed)];
}

function Comparison(props: { protocol: Protocol; models: ModelInfo[]; selected: string[] }) {
  const [curve, setCurve] = useState<Curve>("roc");
  const { details, error } = useDetails(props.protocol.id, props.selected);
  const name = (id: string) => props.models.find((m) => m.id === id)!.name;
  if (error)
    return (
      <p className="state" role="alert">
        {error}
      </p>
    );
  if (!details.length) return <p className="state">Loading</p>;
  const text = CURVES[curve];
  const series = details.map((d) => {
    const [x, y] = curvePoints(d, curve);
    const markers = curve === "reliability";
    return { id: d.model, label: name(d.model), color: MODEL_COLOR[d.model], x, y, markers };
  });
  const repeats = Math.max(...details.map((d) => d.repeats));
  return (
    <>
      <div className="grid halves">
        <Panel
          title={text.title}
          note={text.note}
          actions={
            <Segmented
              label="Curve"
              value={curve}
              options={[
                { value: "roc", label: "ROC" },
                { value: "pr", label: "PR" },
                { value: "reliability", label: "Calibration" },
              ]}
              onChange={setCurve}
            />
          }
        >
          <Legend items={series} />
          <LineChart
            label={text.title}
            series={series}
            xDomain={[0, 1]}
            yDomain={curve === "pr" ? [0.4, 1] : [0, 1]}
            xLabel={text.x}
            yLabel={text.y}
            height={340}
            diagonal={
              curve === "roc" ? "chance" : curve === "reliability" ? "perfect calibration" : undefined
            }
            formatX={(v) => pct(v, 0)}
            formatY={(v) => pct(v, 0)}
          />
        </Panel>
        <Panel
          title="Confusion matrices"
          note="Rows: true state. Columns: model output. Percentages are per row."
        >
          <div className="confusions">
            {details.map((d) => (
              <figure key={d.model}>
                <figcaption>
                  <i style={{ background: MODEL_COLOR[d.model] }} />
                  {name(d.model)}
                </figcaption>
                <Confusion matrix={d.confusion} name={name(d.model)} />
              </figure>
            ))}
          </div>
          {repeats > 1 && (
            <p className="note">
              Some models were run {repeats} times, so each window is counted once per run.
            </p>
          )}
        </Panel>
      </div>
      <Panel
        title="Accuracy for each person, %"
        note={
          props.protocol.subject_independent
            ? "Each column is a person the model was not trained on. 50 is chance."
            : "These people were also in the training data. 50 is chance."
        }
      >
        <SubjectGrid
          rows={details.map((d) => ({ id: d.model, label: name(d.model), subjects: d.per_subject }))}
        />
      </Panel>
    </>
  );
}

function ResultsTable(props: {
  rows: ExperimentSummary[];
  models: ModelInfo[];
  selected: string[];
  sort: keyof Metrics;
  onSort: (key: keyof Metrics) => void;
  onToggle: (id: string) => void;
}) {
  const { rows, selected, sort } = props;
  return (
    <div className="scroll-x">
      <table className="data">
        <thead>
          <tr>
            <th scope="col">Model</th>
            {COLUMNS.map((c) => (
              <th
                key={c.key}
                scope="col"
                className="num"
                aria-sort={sort === c.key ? (c.key === "ece" ? "ascending" : "descending") : undefined}
              >
                <button title={c.title} onClick={() => props.onSort(c.key)}>
                  {c.label}
                </button>
              </th>
            ))}
            <th scope="col" className="num" title="Mean and standard deviation over the 11 people">
              Per person
            </th>
            <th scope="col" className="num" title="Mean per fold, including tuning">
              Fit time
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const on = selected.includes(r.model);
            const m = props.models.find((x) => x.id === r.model)!;
            return (
              <tr key={r.model} className={on ? "on" : undefined}>
                <th scope="row">
                  <label className="check" title={m.summary}>
                    <input
                      type="checkbox"
                      checked={on}
                      disabled={on ? selected.length === 1 : selected.length >= MAX}
                      onChange={() => props.onToggle(r.model)}
                      style={{ accentColor: MODEL_COLOR[r.model] }}
                    />
                    {m.name}
                  </label>
                </th>
                {COLUMNS.map((c) => (
                  <td key={c.key} className={`num ${sort === c.key ? "strong" : ""}`}>
                    {c.percent ? pct(r.metrics[c.key]) : r.metrics[c.key].toFixed(3)}
                  </td>
                ))}
                <td className="num">
                  {(r.subject_accuracy.mean * 100).toFixed(1)} ±{" "}
                  {(r.subject_accuracy.std * 100).toFixed(1)}
                </td>
                <td className="num">{r.fit_seconds.toFixed(0)} s</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function Laboratory() {
  const protocols = useApi<Protocol[]>("protocols");
  const models = useApi<ModelInfo[]>("models");
  const experiments = useApi<ExperimentSummary[]>("experiments");
  const [protocolId, setProtocol] = useState("loso");
  const [chosen, setChosen] = useState(["svm_rbf", "xgboost", "eegnet"]);
  const [sort, setSort] = useState<keyof Metrics>("accuracy");

  const body = (protocol: Protocol, ms: ModelInfo[], all: ExperimentSummary[]) => {
    const direction = sort === "ece" ? -1 : 1;
    const rows = all
      .filter((e) => e.protocol === protocol.id)
      .sort((a, b) => (b.metrics[sort] - a.metrics[sort]) * direction);
    if (!rows.length) return <p className="state">No results saved for this protocol yet.</p>;
    const available = chosen.filter((c) => rows.some((r) => r.model === c));
    const selected = available.length ? available : [rows[0].model];
    const toggle = (id: string) =>
      setChosen(selected.includes(id) ? selected.filter((c) => c !== id) : [...selected, id]);
    return (
      <>
        <Panel
          title="Results"
          note={`Select up to ${MAX} models to compare below. Select a column heading to sort.`}
        >
          <ResultsTable
            rows={rows}
            models={ms}
            selected={selected}
            sort={sort}
            onSort={setSort}
            onToggle={toggle}
          />
        </Panel>
        <Comparison protocol={protocol} models={ms} selected={selected} />
      </>
    );
  };

  return (
    <>
      <PageHead title="Model laboratory">
        Compare models under identical conditions. The protocol decides what a score means, so
        choose it first.
      </PageHead>
      <Async of={protocols}>
        {(ps) => {
          const protocol = ps.find((p) => p.id === protocolId)!;
          return (
            <>
              <div className="controls">
                <Segmented
                  label="Evaluation protocol"
                  value={protocolId}
                  options={ps.map((p) => ({ value: p.id, label: p.short }))}
                  onChange={setProtocol}
                />
              </div>
              <div className={`protocol ${protocol.subject_independent ? "good" : "warn"}`}>
                <b>{protocol.subject_independent ? "New people" : "Known people"}</b>
                <p>{protocol.description}</p>
              </div>
              <Async of={models}>
                {(ms) => <Async of={experiments}>{(all) => body(protocol, ms, all)}</Async>}
              </Async>
            </>
          );
        }}
      </Async>
    </>
  );
}
