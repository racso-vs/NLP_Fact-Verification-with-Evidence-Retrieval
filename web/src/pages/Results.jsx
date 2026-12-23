import { useEffect, useState } from "react";
import { getResults } from "../api.js";
import { LABELS } from "../labels.js";

const DATASETS = { climate_fever: "Climate-FEVER", scifact: "SciFact" };
const CARDS = [
  { name: "Climate-FEVER", about: "Claims about climate change, checked with Wikipedia.", claims: "1,380", evidence: "5,240", unit: "Wikipedia sentences", share: [47, 18, 34], splits: "1,103 / 140 / 137", url: "https://github.com/tdiggelm/climate-fever-dataset", paper: "Diggelmann et al., 2020" },
  { name: "SciFact", about: "Claims from biomedical research, checked with papers.", claims: "1,105", evidence: "5,183", unit: "paper abstracts", share: [41, 21, 37], splits: "644 / 161 / 300", url: "https://github.com/allenai/scifact", paper: "Wadden et al., 2020" },
];
const RETRIEVERS = {
  bm25: "Word matching (BM25)", dense: "Embeddings", hybrid_wsum: "Both, weighted scores",
  hybrid_rrf: "Both, merged ranks", rerank: "Both, then cross-encoder",
};
const SYSTEMS = {
  majority: "Most frequent label", claim_only: "Claim only, no evidence",
  zeroshot_bm25: "Base model, BM25", zeroshot_rerank: "Base model, re-ranked",
  zeroshot_oracle: "Base model, correct documents given", finetuned_bm25: "Fine-tuned, BM25",
  finetuned_rerank: "Fine-tuned, re-ranked", finetuned_rerank_learned: "Fine-tuned, learned decision",
  finetuned_oracle: "Fine-tuned, correct documents given", finetuned_lora_rerank: "LoRA, re-ranked",
};
const AXES = {
  retrieval: "Search method", k: "Documents read", aggregation: "Decision rule",
  unit: "What is read at once", max_sentences: "Sentences per document", evidence: "Evidence",
};
const ERRORS = {
  retrieval_miss: ["The search missed it", "no correct document was among the ones read"],
  too_cautious: ["Too careful", "the correct document was read, but the answer was \"not enough evidence\""],
  wrong_polarity: ["Opposite answer", "supports instead of refutes, or the reverse"],
  overclaim: ["Decided without proof", "the annotators found no answer, but the system gave one"],
};
const f3 = (x) => (x == null ? "–" : x.toFixed(3));

export default function Results() {
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);
  const [dataset, setDataset] = useState("climate_fever");
  useEffect(() => { getResults().then(setResults).catch((e) => setError(e.message)); }, []);

  return (
    <div className="page">
      <h1>Data and results</h1>
      <p className="lead">Two datasets from research papers, and what our system does on claims it never saw in training.</p>

      <section>
        <h2>The two datasets</h2>
        <div className="datasets">
          {CARDS.map((d) => (
            <article key={d.name} className="block tint">
              <h3>{d.name}</h3>
              <p>{d.about}</p>
              <dl className="facts">
                <div><dt>claims</dt><dd>{d.claims}</dd></div>
                <div><dt>{d.unit}</dt><dd>{d.evidence}</dd></div>
              </dl>
              <div className="share" role="img" aria-label={`Supported ${d.share[0]}%, refuted ${d.share[1]}%, not enough evidence ${d.share[2]}%`}>
                {["supports", "refutes", "neutral"].map((c, i) => <span key={c} className={c} style={{ flexGrow: d.share[i] }}>{d.share[i]}%</span>)}
              </div>
              <p className="share-key" aria-hidden="true"><span className="supports">supported</span><span className="refutes">refuted</span><span className="neutral">not enough evidence</span></p>
              <p className="small">Train, validation, test: {d.splits}. <a href={d.url} target="_blank" rel="noreferrer">{d.paper}</a></p>
            </article>
          ))}
        </div>
        <p>
          Refuted claims are the rarest, so accuracy alone can be misleading. In Climate-FEVER there are also 154
          disputed claims, where the evidence disagrees. We kept them out of these numbers. Its collection only has the
          sentences shown to the annotators, so searching it is easier than searching all of Wikipedia.
        </p>
      </section>

      {error && <p className="error" role="alert">{error}</p>}
      {results && (
        <>
          <div className="switch" role="group" aria-label="Dataset shown in the results">
            {Object.entries(DATASETS).map(([id, name]) => (
              <button key={id} type="button" aria-pressed={dataset === id} onClick={() => setDataset(id)}>{name}</button>
            ))}
          </div>
          <Retrieval data={results.retrieval?.[dataset]} name={DATASETS[dataset]} />
          <Verification data={results.end_to_end?.[dataset]} name={DATASETS[dataset]}
            significance={results.significance} dataset={dataset} />
          <Ablations data={results.ablations?.[dataset]} />
          <Errors data={results.errors?.datasets?.[dataset]} />
        </>
      )}
    </div>
  );
}

const Pending = ({ what, command }) => (
  <p className="pending">{what} not available yet. The numbers appear here after <code>{command}</code>.</p>
);

/* One row per system: a dot for the score, a band for its 95% confidence interval, on a 0-1 axis. */
function IntervalPlot({ rows, label }) {
  return (
    <div className="plot" role="table" aria-label={label}>
      <div role="row" className="plot-row head">
        <span role="columnheader">System</span><span role="columnheader" className="axis" aria-label="95% interval"><i>0</i><i>0.5</i><i>1</i></span>
        <span role="columnheader">Score</span>
      </div>
      {rows.map((r) => (
        <div role="row" className="plot-row" key={r.name} title={`${r.name}: ${f3(r.value)}, 95% interval ${f3(r.low)} to ${f3(r.high)}`}>
          <span role="rowheader">{r.name}</span>
          <span role="cell" className="track" aria-label={`${f3(r.low)} to ${f3(r.high)}`}>
            <span className="ci" style={{ left: `${r.low * 100}%`, width: `${(r.high - r.low) * 100}%` }} />
            <span className="dot" style={{ left: `${r.value * 100}%` }} />
          </span>
          <span role="cell" className="num">{f3(r.value)}</span>
        </div>
      ))}
    </div>
  );
}

const byName = (data, names) => Object.keys(names).filter((k) => data[k]);

function Retrieval({ data, name }) {
  if (!data) return <section className="block"><h2>Does the search find the evidence?</h2><Pending what="Search results are" command="make retrieval" /></section>;
  const systems = byName(data, RETRIEVERS);
  return (
    <section className="block">
      <h2>Does the search find the evidence?</h2>
      <p>Mean reciprocal rank (MRR) on the {data[systems[0]].n_evaluated} test claims of {name} that have evidence.</p>
      <IntervalPlot label="MRR of each search method" rows={systems.map((s) => ({
        name: RETRIEVERS[s], value: data[s].mrr, low: data[s].mrr_ci95[0], high: data[s].mrr_ci95[1] }))} />
      <aside className="how">
        <h3>How to read it</h3>
        <p>If the first correct document is in position 1, the claim scores 1. In position 2 it scores 0.5, in position 4 it scores 0.25.
          MRR is the average. The band is the 95% confidence interval: when two bands overlap a lot, the difference may be luck.</p>
      </aside>
      <details>
        <summary>See the other search metrics</summary>
        <div className="scroll"><table>
          <thead><tr><th scope="col">Method</th><th scope="col">Recall@1</th><th scope="col">Recall@5</th><th scope="col">Recall@10</th><th scope="col">Hit@10</th></tr></thead>
          <tbody>{systems.map((s) => (
            <tr key={s}><th scope="row">{RETRIEVERS[s]}</th>{["recall@1", "recall@5", "recall@10", "hit@10"].map((m) => <td key={m}>{f3(data[s][m])}</td>)}</tr>
          ))}</tbody>
        </table></div>
        <p className="small">Recall@10 is the share of the correct documents found in the first 10. Hit@10 is the share of claims with at least one correct document in the first 10.</p>
      </details>
    </section>
  );
}

function Verification({ data, name, significance, dataset }) {
  if (!data) return <section className="block"><h2>Is the verdict correct?</h2><Pending what="Verdict results are" command="make evaluate" /></section>;
  const systems = byName(data, SYSTEMS);
  const main = data.finetuned_rerank ?? data.zeroshot_rerank;
  const tests = Object.entries(significance ?? {}).filter(([k]) => k.startsWith(`${dataset}_test: `));
  const short = { SUPPORTS: "Supported", REFUTES: "Refuted", NOT_ENOUGH_INFO: "Not enough" };
  return (
    <section className="block">
      <h2>Is the verdict correct?</h2>
      <p>Macro-F1 on the {data[systems[0]].n} test claims of {name}.</p>
      <IntervalPlot label="Macro-F1 of each system" rows={systems.map((s) => ({
        name: SYSTEMS[s], value: data[s].macro_f1, low: data[s].macro_f1_ci95[0], high: data[s].macro_f1_ci95[1] }))} />
      <aside className="how">
        <h3>How to read it</h3>
        <p>F1 mixes two questions for one label: how many of its claims are found, and how many of the answers are right. Macro-F1 is
          the average over the three labels, so the rare "refuted" counts as much as the others. "Correct documents given" is the
          score we would get with a perfect search.</p>
      </aside>
      {main && (
        <details>
          <summary>See which labels are confused</summary>
          <div className="scroll"><table className="confusion">
            <caption>Rows are the correct label, columns are the answer of the system ({SYSTEMS[data.finetuned_rerank ? "finetuned_rerank" : "zeroshot_rerank"]}).</caption>
            <thead><tr><th></th>{LABELS.map((l) => <th key={l} scope="col">{short[l]}</th>)}</tr></thead>
            <tbody>{LABELS.map((g) => (
              <tr key={g}><th scope="row">{short[g]}</th>{LABELS.map((p) => <td key={p} className={g === p ? "right" : ""}>{main.confusion[g][p]}</td>)}</tr>
            ))}</tbody>
          </table></div>
        </details>
      )}
      <details>
        <summary>See accuracy, FEVER score and significance tests</summary>
        <div className="scroll"><table>
          <thead><tr><th scope="col">System</th><th scope="col">Accuracy</th><th scope="col">Macro-F1</th><th scope="col">Evidence F1</th><th scope="col">FEVER score</th></tr></thead>
          <tbody>{systems.map((s) => (
            <tr key={s}><th scope="row">{SYSTEMS[s]}</th><td>{f3(data[s].accuracy)}</td><td>{f3(data[s].macro_f1)}</td><td>{f3(data[s].evidence_f1)}</td><td>{f3(data[s].fever_score)}</td></tr>
          ))}</tbody>
        </table></div>
        <p className="small">The FEVER score counts a claim only if the label is right and a correct document is in the evidence.</p>
        {tests.length > 0 && (
          <div className="scroll"><table>
            <caption>McNemar test. Under 0.05, the difference between the two systems is probably not luck.</caption>
            <thead><tr><th scope="col">First system</th><th scope="col">Second system</th><th scope="col">Only first right</th><th scope="col">Only second right</th><th scope="col">p-value</th></tr></thead>
            <tbody>{tests.map(([k, t]) => {
              const [a, b] = k.split(": ")[1].split(" vs ");
              return <tr key={k}><td>{SYSTEMS[a] ?? a}</td><td>{SYSTEMS[b] ?? b}</td><td>{t.a_only_correct}</td><td>{t.b_only_correct}</td><td>{t.p_value < 0.001 ? "< 0.001" : f3(t.p_value)}</td></tr>;
            })}</tbody>
          </table></div>
        )}
      </details>
    </section>
  );
}

function Ablations({ data }) {
  return (
    <section className="block">
      <h2>What matters in the system?</h2>
      {!data ? <Pending what="Ablations are" command="make ablations" /> : (
        <>
          <p>We change one choice at a time and keep the rest fixed. We choose with the validation score, the test score is only a check.</p>
          <div className="scroll"><table>
            <thead><tr><th scope="col">Choice</th><th scope="col">Value</th><th scope="col">Macro-F1, validation</th><th scope="col">Macro-F1, test</th></tr></thead>
            {Object.entries(data).map(([axis, values]) => (
              <tbody key={axis}>{Object.entries(values).map(([value, r], i, all) => (
                <tr key={value}>{i === 0 && <th scope="rowgroup" rowSpan={all.length}>{AXES[axis] ?? axis}</th>}
                  <td>{axis === "retrieval" ? RETRIEVERS[value] ?? value : value === "None" ? "all" : value}</td>
                  <td>{f3(r.val_macro_f1)}</td><td>{f3(r.test_macro_f1)}</td></tr>
              ))}</tbody>
            ))}
          </table></div>
        </>
      )}
    </section>
  );
}

function Errors({ data }) {
  return (
    <section className="block">
      <h2>Where does it fail?</h2>
      {!data ? <Pending what="The error analysis is" command="make errors" /> : (
        <>
          <p>{data.n_errors} errors on {data.n_claims} claims (validation and test together).</p>
          <dl className="errors">
            {Object.entries(ERRORS).map(([id, [title, text]]) => {
              const n = data.categories[id] ?? 0;
              return (
                <div key={id}><dt>{title}<small>{text}</small></dt>
                  <dd className="track"><span className="fill" style={{ width: `${(100 * n) / Math.max(data.n_errors, 1)}%` }} /></dd>
                  <dd className="num">{n}</dd></div>
              );
            })}
          </dl>
        </>
      )}
    </section>
  );
}
