import { line } from "d3-shape";
import {
  useApi,
  type Comparison,
  type DatasetInfo,
  type ExperimentSummary,
  type Legacy,
  type ModelInfo,
  type SignalWindow,
} from "../api";
import { GapChart } from "../charts/Evaluation";
import { Async, Legend, Panel, tipProps, TipRow } from "../components/ui";
import { useWidth } from "../hooks";
import { C, pct, pValue } from "../theme";

/**
 * Subject 5's most typical window of each state: the one whose five Oz band powers are
 * closest to that state's median. Chosen this way so the pair is not cherry-picked.
 */
const ALERT_WINDOW = 663;
const DROWSY_WINDOW = 733;

function Trace({ window: w }: { window: SignalWindow }) {
  const [ref, width] = useWidth<HTMLDivElement>(600);
  const oz = w.filtered[w.channels.indexOf("Oz")];
  const height = 76;
  const d = line<number>(
    (_, i) => (i / (oz.length - 1)) * width,
    (v) => height / 2 - Math.max(-36, Math.min(36, v * 0.95)),
  )(oz);
  return (
    <div ref={ref} className="hero-trace">
      <svg width={width} height={height} role="img" aria-label={`Oz signal, ${w.state}, subject ${w.subject}`}>
        <path
          d={d ?? ""}
          fill="none"
          stroke={w.state === "alert" ? C.alert : C.drowsy}
          strokeWidth={1.5}
          strokeLinejoin="round"
        />
      </svg>
      <span>
        <i style={{ background: w.state === "alert" ? C.alert : C.drowsy }} />
        {w.state === "alert" ? "Alert" : "Drowsy"}
      </span>
    </div>
  );
}

function Hero() {
  const legacy = useApi<Legacy>("legacy");
  const alert = useApi<SignalWindow>(`windows/${ALERT_WINDOW}`);
  const drowsy = useApi<SignalWindow>(`windows/${DROWSY_WINDOW}`);
  return (
    <section className="hero">
      <div className="hero-text">
        <h1>Can brain activity reveal a drowsy driver the model has never met?</h1>
        <p className="lede">
          Seven models read three seconds of 30-channel EEG and decide: alert or drowsy. Each one is
          tested on people it was not trained on.
        </p>
        <Async of={legacy} height={120}>
          {(l) => {
            const m = l.models.xgboost;
            return (
              <div className="finding">
                <div>
                  <b>{pct(m.holdout_accuracy, 0)}</b>
                  <span>original XGBoost, tested on people it already knew</span>
                </div>
                <svg viewBox="0 0 44 16" width="44" height="16" aria-hidden>
                  <path d="M0 8h40M34 2l7 6-7 6" fill="none" stroke={C.ink3} strokeWidth="1.5" />
                </svg>
                <div>
                  <b className="accent">{pct(m.loso_accuracy_mean, 0)}</b>
                  <span>same model, tested on new people</span>
                </div>
              </div>
            );
          }}
        </Async>
      </div>
      <div className="hero-signal">
        <Async of={alert} height={76}>{(w) => <Trace window={w} />}</Async>
        <Async of={drowsy} height={76}>{(w) => <Trace window={w} />}</Async>
        {alert.data && drowsy.data && (
          <p className="note">
            Subject {alert.data.subject}'s most typical window of each state, recorded at the back of
            the head (Oz). 3 seconds, same scale.
          </p>
        )}
      </div>
    </section>
  );
}

function BestResult({
  experiments,
  models,
}: {
  experiments: ExperimentSummary[];
  models: ModelInfo[];
}) {
  const comparison = useApi<Comparison>("comparison");
  const loso = experiments
    .filter((e) => e.protocol === "loso")
    .sort((a, b) => b.subject_accuracy.mean - a.subject_accuracy.mean);
  const best = loso[0];
  if (!best) return <p className="state">No leave-one-subject-out result has been saved yet.</p>;
  const name = models.find((m) => m.id === best.model)!.name;
  return (
    <>
      <div className="headline-number">
        <b>{pct(best.subject_accuracy.mean)}</b>
        <span>
          mean accuracy across 11 unseen people
          <br />± {(best.subject_accuracy.std * 100).toFixed(1)} points between people
        </span>
      </div>
      <dl className="facts">
        <div>
          <dt>Model</dt>
          <dd>{name}</dd>
        </div>
        <div>
          <dt>Macro F1</dt>
          <dd>{best.metrics.macro_f1.toFixed(3)}</dd>
        </div>
        <div>
          <dt>ROC-AUC</dt>
          <dd>{best.metrics.roc_auc.toFixed(3)}</dd>
        </div>
        <div>
          <dt>Drowsy recall</dt>
          <dd>{pct(best.metrics.recall)}</dd>
        </div>
        <div>
          <dt>Best and worst person</dt>
          <dd>
            {pct(best.subject_accuracy.max, 0)} and {pct(best.subject_accuracy.min, 0)}
          </dd>
        </div>
        <div>
          <dt>95% interval, pooled accuracy</dt>
          <dd>
            {pct(best.ci95.accuracy[0], 0)} to {pct(best.ci95.accuracy[1], 0)}
          </dd>
        </div>
      </dl>
      {comparison.data && (
        <p className="note">
          {(() => {
            const clear = comparison.data.versus_best.filter((r) => r.p_holm < 0.05);
            const lowest = Math.min(...comparison.data.versus_best.map((r) => r.p_holm));
            return clear.length
              ? `Significantly better than ${clear.length} of the other ${comparison.data.versus_best.length} models (Holm-adjusted p < 0.05).`
              : `With 11 people, its lead over the other models is not statistically significant (smallest adjusted p = ${pValue(lowest)}).`;
          })()}
        </p>
      )}
    </>
  );
}

function SubjectBars({ info }: { info: DatasetInfo }) {
  const max = Math.max(...info.subjects.map((s) => s.alert));
  return (
    <>
      <div className="subject-bars" role="list" aria-label="Windows per subject">
        {info.subjects.map((s) => (
          <div
            key={s.subject}
            role="listitem"
            tabIndex={0}
            aria-label={`Subject ${s.subject}: ${s.alert} alert and ${s.drowsy} drowsy windows`}
            {...tipProps(
              <>
                <div className="tip-head">Subject {s.subject}</div>
                <TipRow color={C.alert} value={String(s.alert)} label="alert windows" />
                <TipRow color={C.drowsy} value={String(s.drowsy)} label="drowsy windows" />
              </>,
            )}
          >
            <span className="columns">
              <i style={{ height: `${(s.alert / max) * 100}%`, background: C.alert }} />
              <i style={{ height: `${(s.drowsy / max) * 100}%`, background: C.drowsy }} />
            </span>
            <small>S{s.subject}</small>
          </div>
        ))}
      </div>
      <Legend
        items={[
          { label: "Alert windows", color: C.alert },
          { label: "Drowsy windows", color: C.drowsy },
        ]}
      />
    </>
  );
}

export function Overview() {
  const experiments = useApi<ExperimentSummary[]>("experiments");
  const models = useApi<ModelInfo[]>("models");
  const dataset = useApi<DatasetInfo>("dataset");
  return (
    <>
      <Hero />
      <div className="grid wide-left">
        <Panel
          title="What testing on new people changes"
          note="Every model looks better when windows from the same person are in training and test."
          actions={<a className="text-link" href="#/laboratory">Compare models</a>}
        >
          <Async of={models} height={300}>
            {(ms) => (
              <Async of={experiments} height={300}>
                {(es) => {
                  const find = (p: string, m: string) =>
                    es.find((e) => e.protocol === p && e.model === m)?.subject_accuracy.mean;
                  const rows = ms
                    .map((m) => ({
                      id: m.id,
                      label: m.name,
                      seen: find("window_kfold", m.id),
                      unseen: find("loso", m.id),
                    }))
                    .filter((r): r is typeof r & { seen: number; unseen: number } =>
                      r.seen !== undefined && r.unseen !== undefined)
                    .sort((a, b) => b.unseen - a.unseen);
                  return rows.length ? (
                    <>
                      <Legend
                        items={[
                          { label: "New people (leave-one-subject-out)", color: C.accent },
                          { label: "Known people (random windows)", color: C.ink2, hollow: true },
                        ]}
                      />
                      <GapChart rows={rows} />
                    </>
                  ) : (
                    <p className="state">Run `drowsiness run` to produce results.</p>
                  );
                }}
              </Async>
            )}
          </Async>
        </Panel>
        <Panel title="Best verified result">
          <Async of={models} height={260}>
            {(ms) => (
              <Async of={experiments} height={260}>
                {(es) => <BestResult experiments={es} models={ms} />}
              </Async>
            )}
          </Async>
        </Panel>
      </div>
      <div className="grid wide-right">
        <Panel title="Dataset">
          <Async of={dataset} height={220}>
            {(d) => (
              <>
                <dl className="facts">
                  <div>
                    <dt>Windows</dt>
                    <dd>{d.windows.toLocaleString("en")}</dd>
                  </div>
                  <div>
                    <dt>People</dt>
                    <dd>{d.subjects.length}</dd>
                  </div>
                  <div>
                    <dt>Channels</dt>
                    <dd>{d.channels.length}</dd>
                  </div>
                  <div>
                    <dt>Each window</dt>
                    <dd>
                      {d.samples_per_window / d.sfreq} s at {d.sfreq} Hz
                    </dd>
                  </div>
                </dl>
                <p className="note">
                  Driving-simulator recordings, published by{" "}
                  <a href={d.url} target="_blank" rel="noreferrer">
                    {d.author} on Figshare
                  </a>
                  . Labels come from how slowly the driver corrected a drifting lane.
                </p>
              </>
            )}
          </Async>
        </Panel>
        <Panel
          title="Windows per person"
          note="Classes are balanced for every person, so always guessing one class scores 50%."
          actions={<a className="text-link" href="#/signals">Explore the signals</a>}
        >
          <Async of={dataset} height={190}>{(d) => <SubjectBars info={d} />}</Async>
        </Panel>
      </div>
    </>
  );
}
