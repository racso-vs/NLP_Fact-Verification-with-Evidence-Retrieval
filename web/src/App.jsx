import { useEffect, useRef, useState } from "react";
import { getConfig } from "./api.js";
import { REPO } from "./labels.js";
import Demo from "./pages/Demo.jsx";
import Project from "./pages/Project.jsx";
import Report from "./pages/Report.jsx";
import Results from "./pages/Results.jsx";
import Run from "./pages/Run.jsx";

const PAGES = [
  { path: "", name: "Check a claim", page: Demo },
  { path: "project", name: "The project", page: Project },
  { path: "results", name: "Data and results", page: Results },
  { path: "report", name: "Report", page: Report },
  { path: "run", name: "Run it yourself", page: Run },
];
const currentPath = () => window.location.hash.replace(/^#\/?/, "");

export default function App() {
  const [path, setPath] = useState(currentPath);
  const [config, setConfig] = useState(null);
  const [error, setError] = useState(null);
  const main = useRef(null);

  useEffect(() => {
    const onChange = () => {
      setPath(currentPath());
      window.scrollTo(0, 0);
      main.current?.focus({ preventScroll: true });
    };
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);

  useEffect(() => {
    getConfig().then(setConfig).catch((e) => setError(e.message));
  }, []);

  const active = PAGES.find((p) => p.path === path) ?? PAGES[0];
  useEffect(() => {
    document.title = `${active.name} | Fact verification with evidence retrieval`;
  }, [active]);

  return (
    <>
      <header className="top">
        <a className="brand" href="#/">Fact <mark>verification</mark></a>
        <nav aria-label="Pages">
          {PAGES.map((p) => (
            <a key={p.path} href={`#/${p.path}`} aria-current={p === active ? "page" : undefined}>{p.name}</a>
          ))}
          <a href={REPO} target="_blank" rel="noreferrer">GitHub</a>
        </nav>
      </header>
      <main ref={main} tabIndex={-1}>
        {/* The demo stays mounted, so an answer is not lost when visiting another page. */}
        <div hidden={active.page !== Demo}><Demo config={config} configError={error} /></div>
        {active.page !== Demo && <active.page config={config} />}
      </main>
      <footer>
        <p>
          Student project, NLP course, CentraleSupélec and ESSEC, 2026. The system only knows its two
          collections of documents, and it makes mistakes: it is not medical or scientific advice.
        </p>
      </footer>
    </>
  );
}
