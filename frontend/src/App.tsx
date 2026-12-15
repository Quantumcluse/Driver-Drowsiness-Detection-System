import { useEffect, type ComponentType } from "react";
import { useApi } from "./api";
import { hideTip, TooltipLayer } from "./components/ui";
import { useRoute } from "./hooks";
import { Experiments } from "./pages/Experiments";
import { Explain } from "./pages/Explain";
import { Laboratory } from "./pages/Laboratory";
import { Overview } from "./pages/Overview";
import { Playground } from "./pages/Playground";
import { Signals } from "./pages/Signals";

const PAGES: Record<string, { label: string; view: ComponentType }> = {
  overview: { label: "Overview", view: Overview },
  signals: { label: "Signal explorer", view: Signals },
  laboratory: { label: "Model laboratory", view: Laboratory },
  explain: { label: "Explainability", view: Explain },
  predict: { label: "Prediction", view: Playground },
  experiments: { label: "Experiments", view: Experiments },
};

interface Health {
  status: "ok" | "degraded";
  raw_data_available: boolean;
  experiments: number;
}

function ApiStatus() {
  const { data, error } = useApi<Health>("health");
  if (error) return <p className="api-status bad">API offline</p>;
  if (!data) return <p className="api-status">Connecting</p>;
  if (!data.raw_data_available) return <p className="api-status warn">Raw EEG not installed</p>;
  return (
    <p className={`api-status ${data.status === "ok" ? "good" : "warn"}`}>
      {data.experiments} experiments loaded
    </p>
  );
}

export function App() {
  const route = useRoute("overview");
  const active = PAGES[route] ? route : "overview";
  const { label, view: View } = PAGES[active];
  useEffect(() => {
    document.title = `${label} · Vigil`;
    hideTip();
    // The menu scrolls sideways on small screens.
    const link = document.querySelector<HTMLElement>("nav [aria-current]");
    const list = link?.closest("ul");
    if (link && list) list.scrollLeft = link.offsetLeft - list.offsetLeft - 16;
  }, [label]);
  return (
    <>
      <a
        className="skip"
        href="#main"
        onClick={(e) => {
          e.preventDefault(); // the hash is used for routing
          document.getElementById("main")?.focus();
        }}
      >
        Skip to content
      </a>
      <div className="shell">
        <nav aria-label="Sections">
          <a className="brand" href="#/overview">
            <svg viewBox="0 0 32 20" width="32" height="20" aria-hidden>
              <path
                d="M1 11h6l2.5-8 4 15 3.5-11 2.5 4H31"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            <span>
              Vigil
              <small>EEG research</small>
            </span>
          </a>
          <ul>
            {Object.entries(PAGES).map(([id, p]) => (
              <li key={id}>
                <a href={`#/${id}`} aria-current={id === active ? "page" : undefined}>
                  {p.label}
                </a>
              </li>
            ))}
          </ul>
          <div className="nav-foot">
            <ApiStatus />
            <p>Offline research demo. Not a medical or driver safety device.</p>
          </div>
        </nav>
        <main id="main" tabIndex={-1}>
          <View key={active} />
        </main>
      </div>
      <TooltipLayer />
    </>
  );
}
