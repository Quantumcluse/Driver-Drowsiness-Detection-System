import { useState } from "react";
import { useApi, type Contrast, type DatasetInfo, type Explanation, type ModelInfo } from "../api";
import { Bars } from "../charts/Bars";
import { Beeswarm } from "../charts/Beeswarm";
import { HeadMap, ScaleBar } from "../charts/HeadMap";
import { Async, PageHead, Panel, Segmented } from "../components/ui";
import { featureKind, featureLabel, pct, signed } from "../theme";

const title = (s: string) => s[0].toUpperCase() + s.slice(1);

function Swap({ swap, info }: { swap: Explanation["swap"]; info: DatasetInfo | null }) {
  const { bands, channels } = swap;
  const peak = Math.max(...channels.map((c) => c.mean), 0.005);
  const top = [...channels].sort((a, b) => b.mean - a.mean).slice(0, 3);
  return (
    <div className="grid halves">
      <Panel
        title="Which frequencies matter"
        note="Drop in ROC-AUC when one band is swapped with another window of the same person. The line is ± 1 SD over 11 people."
      >
        <Bars
          label="Importance by frequency band"
          labelWidth={126}
          rowHeight={46}
          rows={bands.map((b) => ({
            id: b.band,
            label: `${title(b.band)} ${info ? `${info.bands[b.band].join("–")} Hz` : ""}`,
            value: b.mean,
            spread: b.std,
            detail: `change in AUC without real ${b.band}`,
          }))}
          format={(v) => signed(v, 3)}
          spreadName="SD over people"
        />
      </Panel>
      <Panel
        title="Which electrodes matter"
        note={`The same test, one electrode at a time. Largest: ${top.map((t) => t.channel).join(", ")}. Neighbours carry similar signals, so each one alone looks less important than it is.`}
      >
        <div className="center">
          <HeadMap
            channels={channels.map((c) => c.channel)}
            values={channels.map((c) => Math.max(0, c.mean))}
            domain={[0, peak]}
            size={270}
            labels
            format={(v) => `${v.toFixed(4)} AUC lost`}
            label="Importance by electrode"
          />
        </div>
        <ScaleBar low="0" high={`${peak.toFixed(3)} AUC lost`} scale="sequential" />
      </Panel>
    </div>
  );
}

function Features({ features, model }: { features: Explanation["features"]; model: ModelInfo }) {
  if (!features)
    return (
      <Panel title="Feature contributions">
        <p className="state">
          {model.family === "deep"
            ? `${model.name} reads the raw signal, so it has no named features to rank.`
            : `${model.name} has no exact per-feature breakdown.`}{" "}
          Use the band and electrode results above, or choose XGBoost or logistic regression.
        </p>
      </Panel>
    );
  const types = [...features.by_type].sort((a, b) => b.share - a.share);
  const top = features.top.slice(0, 12);
  return (
    <div className="grid wide-left">
      <Panel
        title="Strongest features"
        note={
          features.signed
            ? `${features.method}. Each dot is one window; brighter dots have a higher feature value.`
            : `${features.method}. It ranks features but does not show direction.`
        }
      >
        {features.signed ? (
          <>
            <Beeswarm rows={top} />
            <ScaleBar low="Low value" high="High value" scale="sequential" />
          </>
        ) : (
          <Bars
            label="Feature importance"
            labelWidth={170}
            rows={top.map((f) => ({
              id: f.feature,
              label: featureLabel(f.feature),
              value: f.importance,
            }))}
            format={(v) => v.toFixed(3)}
          />
        )}
      </Panel>
      <Panel title="Share by feature type" note="Total over all 30 channels.">
        <Bars
          label="Attribution by feature type"
          labelWidth={132}
          rowHeight={27}
          rows={types.map((t) => ({
            id: t.name,
            label: title(featureKind(t.name)),
            value: t.share,
          }))}
          format={(v) => pct(v, 0)}
        />
      </Panel>
    </div>
  );
}

function ContrastMaps({ contrast }: { contrast: Contrast }) {
  const limit = Math.max(...contrast.bands.flatMap((b) => b.difference.map(Math.abs)));
  const tests = contrast.bands.flatMap((b) => b.p_value);
  const low = tests.filter((p) => p < 0.05).length;
  return (
    <>
      <div className="maps">
        {contrast.bands.map((b) => (
          <figure key={b.band}>
            <HeadMap
              channels={contrast.channels}
              values={b.difference}
              domain={[-limit, limit]}
              scale="diverging"
              size={168}
              marked={new Set(contrast.channels.filter((_, i) => b.p_value[i] < 0.05))}
              format={(v) => `${signed(v, 1)} dB`}
              label={`${b.band} power, drowsy minus alert`}
            />
            <figcaption>
              {title(b.band)} <small>{b.range.join("–")} Hz</small>
            </figcaption>
          </figure>
        ))}
      </div>
      <ScaleBar
        low={`−${limit.toFixed(1)} dB, more when alert`}
        high={`+${limit.toFixed(1)} dB, more when drowsy`}
        scale="diverging"
      />
      <p className="note">
        Large dots mark p &lt; 0.05 in a paired t-test over 11 people: {low} of {tests.length}{" "}
        tests. They are not corrected for multiple testing, so about{" "}
        {Math.round(tests.length * 0.05)} would be expected by chance.
      </p>
    </>
  );
}

export function Explain() {
  const models = useApi<ModelInfo[]>("models");
  const info = useApi<DatasetInfo>("dataset");
  const contrast = useApi<Contrast>("dataset/contrast");
  const [id, setId] = useState("xgboost");
  const explanation = useApi<Explanation>(`explanations/${id}`);
  return (
    <>
      <PageHead title="Explainability">
        What each model relies on, measured on people it was not trained on. These are predictive
        patterns. They do not show what causes drowsiness in the brain.
      </PageHead>
      <Async of={models}>
        {(ms) => (
          <>
            <div className="controls">
              <Segmented
                label="Model"
                value={id}
                options={ms.map((m) => ({ value: m.id, label: m.name }))}
                onChange={setId}
              />
            </div>
            <Async of={explanation} height={420}>
              {(e) => (
                <>
                  <Swap swap={e.swap} info={info.data} />
                  <Features features={e.features} model={ms.find((m) => m.id === e.model)!} />
                </>
              )}
            </Async>
          </>
        )}
      </Async>
      <Panel
        title="What differs in the recordings themselves"
        note="Band power, drowsy minus alert, averaged over people. No model is involved."
      >
        <Async of={contrast} height={220}>
          {(c) => <ContrastMaps contrast={c} />}
        </Async>
      </Panel>
    </>
  );
}
