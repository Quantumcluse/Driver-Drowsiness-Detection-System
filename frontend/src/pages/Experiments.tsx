import { useState } from "react";
import {
  useApi,
  type Ablation,
  type Comparison,
  type Experiment,
  type ExperimentSummary,
  type Fold,
  type Legacy,
  type ModelInfo,
  type Protocol,
} from "../api";
import { Async, PageHead, Panel, Segmented } from "../components/ui";
import { C, pct, pValue, sequential, signed } from "../theme";

type View = "results" | "ablation" | "significance" | "v1";
const points = (v: number) => (v * 100).toFixed(1);
const nameOf = (models: ModelInfo[], id: string) => models.find((m) => m.id === id)!.name;

function Command({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    await navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };
  return (
    <div className="command">
      <code>{text}</code>
      <button className="button" onClick={copy}>
        {copied ? "Copied" : "Copy"}
      </button>
    </div>
  );
}

function Folds({ folds }: { folds: Fold[] }) {
  return (
    <div className="scroll-x tall">
      <table className="data">
        <thead>
          <tr>
            <th scope="col">Repeat</th>
            <th scope="col">Test subjects</th>
            <th scope="col" className="num">Train / test</th>
            <th scope="col" className="num">Accuracy</th>
            <th scope="col" className="num">Fit time</th>
            <th scope="col">Chosen without test data</th>
          </tr>
        </thead>
        <tbody>
          {folds.map((f) => (
            <tr key={`${f.repeat}-${f.fold}`}>
              <td>{f.repeat + 1}</td>
              <td>
                {f.test_subjects.length === 11
                  ? "all 11"
                  : f.test_subjects.map((s) => `S${s}`).join(", ")}
              </td>
              <td className="num">
                {f.n_train} / {f.n_test}
              </td>
              <td className="num">{pct(f.accuracy)}</td>
              <td className="num">{f.fit_seconds.toFixed(0)} s</td>
              <td>
                {f.best_params
                  ? Object.entries(f.best_params)
                      .map(([k, v]) => `${k} ${v}`)
                      .join(", ")
                  : `epoch ${f.best_epoch} of ${f.epochs_run}`}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Detail({ protocol, model, name }: { protocol: Protocol; model: string; name: string }) {
  const detail = useApi<Experiment>(`experiments/${protocol.id}/${model}`);
  return (
    <Async of={detail} height={300}>
      {(d) => (
        <Panel
          title={`${name}, ${protocol.short}`}
          note={`${d.folds.length} training runs, saved ${new Date(d.provenance.created).toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" })}`}
        >
          <dl className="facts">
            <div>
              <dt>Pooled accuracy, 95% interval</dt>
              <dd>
                {pct(d.metrics.accuracy)}{" "}
                <small>({d.ci95.accuracy.map((v) => pct(v, 0)).join("–")})</small>
              </dd>
            </div>
            <div>
              <dt>ROC-AUC, 95% interval</dt>
              <dd>
                {d.metrics.roc_auc.toFixed(3)}{" "}
                <small>({d.ci95.roc_auc.map((v) => v.toFixed(2)).join("–")})</small>
              </dd>
            </div>
            <div>
              <dt>Accuracy of each repeat</dt>
              <dd>{d.repeat_accuracy.map((v) => pct(v)).join(", ")}</dd>
            </div>
            <div>
              <dt>Base seed</dt>
              <dd>{d.config.seed}</dd>
            </div>
            <div>
              <dt>Config hash</dt>
              <dd>{d.provenance.config_hash}</dd>
            </div>
            <div>
              <dt>Commit</dt>
              <dd>{d.provenance.git_commit ?? "unknown"}</dd>
            </div>
          </dl>
          <Command text={`drowsiness run --protocol ${protocol.id} --models ${model}`} />
          <details>
            <summary>All {d.folds.length} training runs</summary>
            <Folds folds={d.folds} />
          </details>
          <details>
            <summary>Full configuration and package versions</summary>
            <pre>{JSON.stringify({ ...d.provenance, config: d.config }, null, 2)}</pre>
          </details>
        </Panel>
      )}
    </Async>
  );
}

function Results({ models, protocols }: { models: ModelInfo[]; protocols: Protocol[] }) {
  const experiments = useApi<ExperimentSummary[]>("experiments");
  const [cell, setCell] = useState<[string, string]>(["loso", "svm_rbf"]);
  return (
    <>
      <Panel
        title="Every protocol and model"
        note="Mean accuracy over 11 people ± SD between people, %. Select a result to see how it was produced."
      >
        <Async of={experiments} height={280}>
          {(es) => (
            <div className="scroll-x">
              <table className="matrix">
                <thead>
                  <tr>
                    <td />
                    {protocols.map((p) => (
                      <th key={p.id} scope="col" title={p.description}>
                        {p.short}
                        <small>{p.subject_independent ? "new people" : "known people"}</small>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {models.map((m) => (
                    <tr key={m.id}>
                      <th scope="row">{m.name}</th>
                      {protocols.map((p) => {
                        const e = es.find((x) => x.protocol === p.id && x.model === m.id);
                        if (!e)
                          return (
                            <td key={p.id} className="none">
                              not run
                            </td>
                          );
                        const { mean, std } = e.subject_accuracy;
                        return (
                          <td key={p.id}>
                            <button
                              aria-pressed={cell[0] === p.id && cell[1] === m.id}
                              aria-label={`${m.name}, ${p.name}: ${pct(mean)}`}
                              onClick={() => setCell([p.id, m.id])}
                              style={{
                                background: sequential((mean - 0.55) / 0.4),
                                color: mean > 0.8 ? "#0b1110" : C.ink,
                              }}
                            >
                              {points(mean)}
                              <small>± {points(std)}</small>
                            </button>
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Async>
      </Panel>
      <Detail
        protocol={protocols.find((p) => p.id === cell[0])!}
        model={cell[1]}
        name={nameOf(models, cell[1])}
      />
    </>
  );
}

function AblationView({ models }: { models: ModelInfo[] }) {
  const ablation = useApi<Ablation>("ablation");
  return (
    <Panel
      title="Effect of preprocessing and features"
      note="Leave-one-subject-out with two fixed, untuned models. Not used to choose the main configuration, which would be tuning on the test subjects."
    >
      <Async of={ablation} height={260}>
        {(a) => {
          const ids = Object.keys(a.variants[0].models);
          return (
            <div className="scroll-x">
              <table className="data">
                <thead>
                  <tr>
                    <th scope="col">Variant</th>
                    <th scope="col" className="num">Features</th>
                    {ids.flatMap((m) => [
                      <th key={`${m}-acc`} scope="col" className="num">
                        {nameOf(models, m)}, accuracy
                      </th>,
                      <th key={`${m}-auc`} scope="col" className="num">
                        {nameOf(models, m)}, AUC
                      </th>,
                    ])}
                  </tr>
                </thead>
                <tbody>
                  {a.variants.map((v) => (
                    <tr key={v.id} className={v.id === "v2_default" ? "on" : undefined}>
                      <th scope="row">{v.label}</th>
                      <td className="num">{v.n_features}</td>
                      {ids.flatMap((m) => [
                        <td key={`${m}-acc`} className="num">
                          {points(v.models[m].accuracy_mean)} ± {points(v.models[m].accuracy_std)}
                        </td>,
                        <td key={`${m}-auc`} className="num">
                          {v.models[m].auc_mean.toFixed(3)}
                        </td>,
                      ])}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        }}
      </Async>
    </Panel>
  );
}

function Significance({ models }: { models: ModelInfo[] }) {
  const comparison = useApi<Comparison>("comparison");
  return (
    <Async of={comparison} height={400}>
      {(c) => (
        <>
          <Panel
            title={`Is ${nameOf(models, c.reference_model)} really the best?`}
            note={`${c.test}.`}
          >
            <div className="scroll-x">
              <table className="data">
                <thead>
                  <tr>
                    <th scope="col">{nameOf(models, c.reference_model)} against</th>
                    <th scope="col" className="num">Lead, points</th>
                    <th scope="col" className="num">Better on</th>
                    <th scope="col" className="num">p</th>
                    <th scope="col" className="num">p, adjusted</th>
                  </tr>
                </thead>
                <tbody>
                  {c.versus_best.map((r) => (
                    <tr key={r.model}>
                      <th scope="row">{nameOf(models, r.model)}</th>
                      <td className="num">{signed(r.mean_difference * 100, 1)}</td>
                      <td className="num">{r.subjects_better} of 11 people</td>
                      <td className="num">{pValue(r.p_value)}</td>
                      <td className="num">{pValue(r.p_holm)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>
          <Panel
            title="How much the random split overstates"
            note="Accuracy on known people minus accuracy on new people, for the same model."
          >
            <div className="scroll-x">
              <table className="data">
                <thead>
                  <tr>
                    <th scope="col">Model</th>
                    <th scope="col" className="num">Known people</th>
                    <th scope="col" className="num">New people</th>
                    <th scope="col" className="num">Gap, points</th>
                    <th scope="col" className="num">p, adjusted</th>
                  </tr>
                </thead>
                <tbody>
                  {c.leakage_gap.map((r) => (
                    <tr key={r.model}>
                      <th scope="row">{nameOf(models, r.model)}</th>
                      <td className="num">{pct(r.window_kfold)}</td>
                      <td className="num">{pct(r.loso)}</td>
                      <td className="num">{signed(r.gap * 100, 1)}</td>
                      <td className="num">{pValue(r.p_holm)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>
        </>
      )}
    </Async>
  );
}

function VersionOne({ models }: { models: ModelInfo[] }) {
  const legacy = useApi<Legacy>("legacy");
  return (
    <Async of={legacy} height={400}>
      {(l) => (
        <Panel
          title={`The original ${pct(l.models.xgboost.published_accuracy)}, re-examined`}
          note={`V1 split ${l.split.n_train + l.split.n_test} windows at random into ${l.split.n_train} for training and ${l.split.n_test} for testing. ${l.split.subjects_in_both} of 11 people were in both.`}
        >
          <div className="scroll-x">
            <table className="data">
              <thead>
                <tr>
                  <th scope="col">V1 model, unchanged</th>
                  <th scope="col" className="num">Published</th>
                  <th scope="col" className="num">Reproduced</th>
                  <th scope="col" className="num">On new people</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(l.models).map(([id, m]) => (
                  <tr key={id}>
                    <th scope="row">{nameOf(models, id)}</th>
                    <td className="num">{pct(m.published_accuracy)}</td>
                    <td className="num">{pct(m.holdout_accuracy)}</td>
                    <td className="num strong">
                      {points(m.loso_accuracy_mean)} ± {points(m.loso_accuracy_std)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <ul className="findings">
            <li>
              The result was not a lucky seed: 20 other random splits average{" "}
              {pct(l.xgboost_20_random_splits.mean)}.
            </li>
            <li>
              The same features identify <em>which person</em> a window came from{" "}
              {pct(l.subject_identification.accuracy)} of the time, against{" "}
              {pct(l.subject_identification.majority_baseline)} for always guessing the most common
              person. A random split lets a model use that.
            </li>
            <li>
              V1's logistic regression does not reproduce exactly because its solver never
              converged.
            </li>
          </ul>
          <Command text="drowsiness legacy" />
        </Panel>
      )}
    </Async>
  );
}

export function Experiments() {
  const models = useApi<ModelInfo[]>("models");
  const protocols = useApi<Protocol[]>("protocols");
  const [view, setView] = useState<View>("results");
  return (
    <>
      <PageHead title="Experiments">
        Every saved result, the settings behind it and the command that reproduces it.
      </PageHead>
      <div className="controls">
        <Segmented
          label="View"
          value={view}
          options={[
            { value: "results", label: "All results" },
            { value: "ablation", label: "Ablation" },
            { value: "significance", label: "Significance" },
            { value: "v1", label: "V1 reproduction" },
          ]}
          onChange={setView}
        />
      </div>
      <Async of={models}>
        {(ms) => (
          <Async of={protocols}>
            {(ps) => {
              if (view === "results") return <Results models={ms} protocols={ps} />;
              if (view === "ablation") return <AblationView models={ms} />;
              if (view === "significance") return <Significance models={ms} />;
              return <VersionOne models={ms} />;
            }}
          </Async>
        )}
      </Async>
    </>
  );
}
