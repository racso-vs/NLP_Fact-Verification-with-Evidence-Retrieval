import { useState } from "react";
import { REPO } from "../labels.js";

function Code({ children }) {
  const [copied, setCopied] = useState(false);
  async function copy() {
    try {
      await navigator.clipboard.writeText(children);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch { /* clipboard refused by the browser: the text can still be selected */ }
  }
  return <div className="code"><pre><code>{children}</code></pre><button type="button" onClick={copy}>{copied ? "Copied" : "Copy"}</button></div>;
}

const TREE = `src/            the pipeline: search, ranking, verifier, evaluation
configs/        one YAML file per experiment, seed 42 everywhere
server/api.py   Python API used by this website
web/            this website (React and Vite)
app.py          a simpler Gradio demo
results/        metrics of every experiment
tests/          unit tests, no model download needed
notebooks/      statistics of the two datasets
Makefile        one command per step, see "make help"`;

export default function Run() {
  return (
    <div className="page">
      <h1>Run it yourself</h1>
      <p className="lead">
        You need Python 3.10 or newer, Node 22 for the website, and about 10 GB of free space. Everything is in{" "}
        <a href={REPO} target="_blank" rel="noreferrer">the GitHub repository</a>.
      </p>
      <section className="block">
        <h2>Install and get the data</h2>
        <Code>{`git clone ${REPO}.git
cd NLP_Fact-Verification-with-Evidence-Retrieval
make install
make data
make preprocess
make test`}</Code>
      </section>
      <section className="block">
        <h2>Start this website on your computer</h2>
        <p>Without training, it uses the base model. Then open <code>http://localhost:8000</code>.</p>
        <Code>{`make models
make web`}</Code>
      </section>
      <section className="block">
        <h2>Run the experiments</h2>
        <p>
          This runs the search comparison, the training, the evaluation, the ablations and the error analysis. A GPU is
          much faster. The page <a href="#/results">Data and results</a> reads the files it creates.
        </p>
        <Code>make experiments</Code>
      </section>
      <section className="block">
        <h2>Use the API</h2>
        <p>The dataset is <code>climate_fever</code> or <code>scifact</code>. The answer has the verdict and every sentence read, with its scores.</p>
        <Code>{`curl -X POST ${window.location.origin}/api/check \\
  -H "Content-Type: application/json" \\
  -d '{"claim": "Sea levels are rising.", "dataset": "climate_fever"}'`}</Code>
      </section>
      <section className="block">
        <h2>Find your way in the code</h2>
        <pre className="tree">{TREE}</pre>
      </section>
    </div>
  );
}
