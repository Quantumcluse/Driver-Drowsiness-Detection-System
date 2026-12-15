import { scaleLinear } from "d3-scale";
import { tipProps, TipRow } from "../components/ui";
import { useWidth } from "../hooks";
import { C, pct, sequential, signed } from "../theme";

export interface GapRow {
  id: string;
  label: string;
  seen: number;
  unseen: number;
}

/** Accuracy on people in the training set (hollow) against new people (filled). */
export function GapChart({ rows }: { rows: GapRow[] }) {
  const [ref, width] = useWidth<HTMLDivElement>(560);
  const left = width < 460 ? 118 : 146;
  const top = 8;
  const rowHeight = 38;
  const height = rows.length * rowHeight + top + 34;
  const values = rows.flatMap((r) => [r.seen, r.unseen]);
  const domain = [
    Math.min(0.5, Math.floor(Math.min(...values) * 10) / 10),
    Math.ceil(Math.max(...values) * 20) / 20,
  ];
  const x = scaleLinear(domain, [left + 12, width - 46]);
  return (
    <div ref={ref} className="chart">
      <svg width={width} height={height} role="group" aria-label="Accuracy by evaluation protocol for each model">
        {x.ticks(Math.max(3, Math.floor(width / 110))).map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={top} y2={height - 30} stroke={C.line} />
            <text className="tick" x={x(t)} y={height - 12} textAnchor="middle">
              {pct(t, 0)}
              {t === 0.5 ? (width > 420 ? " (chance)" : "") : ""}
            </text>
          </g>
        ))}
        {rows.map((r, i) => {
          const y = top + i * rowHeight + rowHeight / 2;
          return (
            <g
              key={r.id}
              className="mark"
              tabIndex={0}
              aria-label={`${r.label}: ${pct(r.seen)} on known people, ${pct(r.unseen)} on new people`}
              {...tipProps(
                <>
                  <div className="tip-head">{r.label}</div>
                  <TipRow value={pct(r.unseen)} label="new people (LOSO)" />
                  <TipRow value={pct(r.seen)} label="known people (random windows)" />
                  <TipRow value={`${signed((r.unseen - r.seen) * 100, 1)} points`} label="difference" />
                </>,
              )}
            >
              <rect x={0} y={y - rowHeight / 2} width={width} height={rowHeight} fill="transparent" />
              <text className="row-label" x={left - 4} y={y} dy="0.34em" textAnchor="end">
                {r.label}
              </text>
              <line x1={x(r.unseen)} x2={x(r.seen)} y1={y} y2={y} stroke={C.axis} strokeWidth={2} />
              <circle cx={x(r.seen)} cy={y} r={5} fill={C.surface} stroke={C.ink2} strokeWidth={2} />
              <circle cx={x(r.unseen)} cy={y} r={6} fill={C.accent} />
              <text className="value" x={x(Math.max(r.seen, r.unseen)) + 12} y={y} dy="0.34em">
                {pct(r.seen, 0)}
              </text>
              <text className="value strong" x={x(Math.min(r.seen, r.unseen)) - 12} y={y} dy="0.34em" textAnchor="end">
                {pct(r.unseen, 0)}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function Confusion({ matrix, name }: { matrix: [[number, number], [number, number]]; name: string }) {
  const labels = ["Alert", "Drowsy"];
  return (
    <table className="confusion" aria-label={`Confusion matrix for ${name}`}>
      <thead>
        <tr>
          <td />
          {labels.map((l) => (
            <th key={l} scope="col">
              {l}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {matrix.map((row, i) => {
          const total = row[0] + row[1];
          return (
            <tr key={labels[i]}>
              <th scope="row">{labels[i]}</th>
              {row.map((n, j) => {
                const share = n / total;
                return (
                  <td
                    key={j}
                    style={{ background: sequential(share * 0.85), color: share > 0.62 ? "#0b1110" : C.ink }}
                    {...tipProps(
                      <TipRow
                        value={`${n.toLocaleString("en")} of ${total.toLocaleString("en")}`}
                        label={`${labels[i].toLowerCase()} windows called ${labels[j].toLowerCase()}`}
                      />,
                    )}
                  >
                    <b>{pct(share, 0)}</b>
                    <small>{n.toLocaleString("en")}</small>
                  </td>
                );
              })}
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

/** Accuracy for each model (row) on each held-out person (column). */
export function SubjectGrid({
  rows,
}: {
  rows: { id: string; label: string; subjects: { subject: number; accuracy: number }[] }[];
}) {
  const scale = (v: number) => sequential((v - 0.4) / 0.55);
  return (
    <div className="scroll-x">
      <table className="subject-grid">
        <thead>
          <tr>
            <td />
            {rows[0]?.subjects.map((s) => (
              <th key={s.subject} scope="col">
                S{s.subject}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.id}>
              <th scope="row">{r.label}</th>
              {r.subjects.map((s) => (
                <td
                  key={s.subject}
                  style={{ background: scale(s.accuracy), color: s.accuracy > 0.76 ? "#0b1110" : C.ink }}
                  {...tipProps(<TipRow value={pct(s.accuracy)} label={`${r.label} on subject ${s.subject}`} />)}
                >
                  {Math.round(s.accuracy * 100)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
