import { useId, useSyncExternalStore, type MouseEvent, type FocusEvent, type ReactNode } from "react";
import type { Loadable } from "../api";

/* ---------- Tooltip: one shared element, positioned by the hovered or focused mark ---------- */

interface Tip {
  x: number;
  y: number;
  content: ReactNode;
}
let tip: Tip | null = null;
const listeners = new Set<() => void>();
function setTip(next: Tip | null) {
  tip = next;
  listeners.forEach((f) => f());
}
export const hideTip = () => setTip(null);
export const showTip = (e: MouseEvent | FocusEvent, content: ReactNode) => {
  if ("clientX" in e) return setTip({ x: e.clientX, y: e.clientY, content });
  const box = e.currentTarget.getBoundingClientRect();
  setTip({ x: box.left + box.width / 2, y: box.top, content });
};
/** Hover and keyboard-focus handlers for a chart mark. */
export const tipProps = (content: ReactNode) => ({
  onMouseMove: (e: MouseEvent) => showTip(e, content),
  onMouseLeave: hideTip,
  onFocus: (e: FocusEvent) => showTip(e, content),
  onBlur: hideTip,
});

export function TooltipLayer() {
  const current = useSyncExternalStore(
    (f) => {
      listeners.add(f);
      return () => listeners.delete(f);
    },
    () => tip,
  );
  if (!current) return null;
  const flip = current.x > window.innerWidth - 260;
  return (
    <div
      className="tooltip"
      role="status"
      style={{
        left: current.x + (flip ? -14 : 14),
        top: Math.max(8, current.y - 12),
        transform: flip ? "translateX(-100%)" : undefined,
      }}
    >
      {current.content}
    </div>
  );
}

export const TipRow = ({ value, label, color }: { value: string; label: string; color?: string }) => (
  <div className="tip-row">
    {color && <i style={{ background: color }} />}
    <b>{value}</b> <span>{label}</span>
  </div>
);

/* ---------- Layout ---------- */

export function Panel(props: {
  title?: string;
  note?: ReactNode;
  actions?: ReactNode;
  className?: string;
  children: ReactNode;
}) {
  return (
    <section className={`panel ${props.className ?? ""}`}>
      {(props.title || props.actions) && (
        <header>
          <div>
            {props.title && <h2>{props.title}</h2>}
            {props.note && <p className="note">{props.note}</p>}
          </div>
          {props.actions}
        </header>
      )}
      {props.children}
    </section>
  );
}

export const PageHead = ({ title, children }: { title: string; children: ReactNode }) => (
  <div className="page-head">
    <h1>{title}</h1>
    <p>{children}</p>
  </div>
);

/** Renders loading, error (with retry) and ready states of one or more requests. */
export function Async<T>(props: {
  of: Loadable<T>;
  height?: number;
  children: (data: T) => ReactNode;
}) {
  const { data, error, loading, retry } = props.of;
  if (error && !loading)
    return (
      <div className="state" role="alert" style={{ minHeight: props.height }}>
        <p>{error}</p>
        <button className="button" onClick={retry}>
          Try again
        </button>
      </div>
    );
  if (!data)
    return (
      <div className="state" aria-busy="true" style={{ minHeight: props.height ?? 120 }}>
        <span className="loader" aria-hidden />
        <p>Loading</p>
      </div>
    );
  return (
    <div className={loading ? "stale" : undefined} aria-busy={loading}>
      {props.children(data)}
    </div>
  );
}

/* ---------- Controls ---------- */

export function Segmented<T extends string>(props: {
  label: string;
  value: T;
  options: { value: T; label: string; title?: string }[];
  onChange: (value: T) => void;
}) {
  const name = useId();
  return (
    <fieldset className="segmented">
      <legend>{props.label}</legend>
      <div>
        {props.options.map((o) => (
          <label key={o.value} title={o.title}>
            <input
              type="radio"
              name={name}
              checked={o.value === props.value}
              onChange={() => props.onChange(o.value)}
            />
            <span>{o.label}</span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}

export function Select<T extends string | number>(props: {
  label: string;
  value: T;
  options: { value: T; label: string }[];
  onChange: (value: T) => void;
}) {
  return (
    <label className="select">
      <span>{props.label}</span>
      <select
        value={props.value}
        onChange={(e) =>
          props.onChange(props.options.find((o) => String(o.value) === e.target.value)!.value)
        }
      >
        {props.options.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    </label>
  );
}

export const Legend = ({ items }: { items: { label: string; color: string; hollow?: boolean }[] }) => (
  <ul className="legend">
    {items.map((i) => (
      <li key={i.label}>
        <i style={i.hollow ? { boxShadow: `inset 0 0 0 2px ${i.color}` } : { background: i.color }} />
        {i.label}
      </li>
    ))}
  </ul>
);
