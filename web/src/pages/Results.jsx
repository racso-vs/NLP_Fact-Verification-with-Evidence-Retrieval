import { useEffect, useState } from "react";
import { getResults } from "../api.js";
import { LABELS, percent } from "../labels.js";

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
          <Findings results={results} />
          <Training data={results.training} />
          <div className="switch" role="group" aria-label="Dataset shown in the results">
            {Object.entries(DATASETS).map(([id, name]) => (
              <button key={id} type="button" aria-pressed={dataset === id} onClick={() => setDataset(id)}>{name}</button>
            ))}
          </div>
          <Retrieval data={results.retrieval?.[dataset]} name={DATASETS[dataset]} />
          <Verification data={results.end_to_end?.[dataset]} name={DATASETS[dataset]}
            significance={results.significance} dataset={dataset} />
          <Ablations data={results.ablations?.[dataset]} />
          <Errors data={results.errors?.datasets?.[dataset]} dataset={dataset} />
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

/* The main lessons, with the numbers read from the result files. */
function Findings({ results }) {
  const e = results.end_to_end;
  if (!e?.scifact.finetuned_rerank || !e.climate_fever.finetuned_rerank || !results.ablations) return null;
  const [sci, cli] = [e.scifact, e.climate_fever];
  const unit = results.ablations.scifact.unit;
  const items = [
    ["Training made the biggest difference",
      `The macro-F1 on test goes from ${f3(sci.zeroshot_rerank.macro_f1)} to ${f3(sci.finetuned_rerank.macro_f1)} on SciFact, and from ${f3(cli.zeroshot_rerank.macro_f1)} to ${f3(cli.finetuned_rerank.macro_f1)} on Climate-FEVER. Both differences are significant.`],
    ["On SciFact, the search is not the problem",
      `If we give the correct documents to the system, it only goes from ${f3(sci.finetuned_rerank.macro_f1)} to ${f3(sci.finetuned_oracle.macro_f1)}. Most errors come from reading, not from searching.`],
    ["It is better to read sentence by sentence",
      `On SciFact, the score is ${f3(unit.sentence.test_macro_f1)} with single sentences and ${f3(unit.passage.test_macro_f1)} with the whole abstract.`],
    ["Climate-FEVER is still difficult",
      `A model that never reads the evidence gets ${percent(cli.claim_only.accuracy)} of the claims right, and our system gets ${percent(cli.finetuned_rerank.accuracy)}. So the words of a claim already say a lot about its label, and we cannot say that our system is better on this test set.`],
  ];
  return (
    <section className="block">
      <h2>What we learned</h2>
      <dl className="findings">{items.map(([t, text]) => <div key={t}><dt>{t}</dt><dd>{text}</dd></div>)}</dl>
    </section>
  );
}

function Training({ data }) {
  if (!data) return <section className="block"><h2>How did the training go?</h2><Pending what="The training log is" command="make train" /></section>;
  const best = data.history.reduce((a, b) => (b.val_pair_macro_f1 > a.val_pair_macro_f1 ? b : a));
  const counts = data.train_label_counts;
  return (
    <section className="block">
      <h2>How did the training go?</h2>
      <p>
        We fine-tuned a DeBERTa model ({Math.round(data.total_parameters / 1e6)} million parameters) on both datasets together, in{" "}
        {Math.round(data.minutes)} minutes on a MacBook Pro. It learns from pairs of a claim and one sentence.
      </p>
      <dl className="facts">
        <div><dt>training pairs</dt><dd>{data.n_train_pairs.toLocaleString("en")}</dd></div>
        <div><dt>validation pairs</dt><dd>{data.n_val_pairs.toLocaleString("en")}</dd></div>
        <div><dt>best macro-F1 on these pairs</dt><dd>{f3(best.val_pair_macro_f1)}</dd></div>
      </dl>
      <div className="scroll"><table>
        <caption>One epoch is one pass over all the training pairs. We keep the epoch with the best macro-F1.</caption>
        <thead><tr><th scope="col">Epoch</th><th scope="col">Training loss</th><th scope="col">Accuracy, validation</th><th scope="col">Macro-F1, validation</th></tr></thead>
        <tbody>{data.history.map((h) => (
          <tr key={h.epoch} className={h === best ? "kept" : undefined}><th scope="row">{h.epoch}{h === best && ", the one we keep"}</th>
            <td>{f3(h.train_loss)}</td><td>{f3(h.val_pair_accuracy)}</td><td>{f3(h.val_pair_macro_f1)}</td></tr>
        ))}</tbody>
      </table></div>
      <aside className="how">
        <h3>How to read it</h3>
        <p>The loss measures the mistakes on the training pairs, so lower is better. If it keeps going down but the validation score does
          not move, the model is starting to memorize, and more epochs would not help. These scores are for single sentences. The
          score of the whole system is below.</p>
      </aside>
      <p className="small">
        Labels of the training pairs: {counts.SUPPORTS.toLocaleString("en")} supported, {counts.REFUTES.toLocaleString("en")} refuted,{" "}
        {counts.NOT_ENOUGH_INFO.toLocaleString("en")} neutral. The rare labels count more in the loss, to balance them.
      </p>
    </section>
  );
}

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

const VALUES = {
  max: "the most convincing sentence decides", mean: "average of the sentences", vote: "one sentence, one vote",
  learned: "small trained model", sentence: "one sentence", passage: "the whole document",
  retrieved: "found by our search", oracle: "correct documents given", None: "all",
};

function Ablations({ data }) {
  // A choice that changes nothing is not shown (Climate-FEVER documents have only one sentence).
  const varies = (values) => new Set(Object.values(values).map((r) => r.test_macro_f1)).size > 1;
  const axes = Object.entries(data ?? {}).filter(([, values]) => varies(values));
  const same = Object.entries(data ?? {}).filter(([, values]) => !varies(values)).map(([axis]) => AXES[axis] ?? axis);
  return (
    <section className="block">
      <h2>What matters in the system?</h2>
      {!data ? <Pending what="Ablations are" command="make ablations" /> : (
        <>
          <p>We change one choice at a time and keep the rest fixed. We choose with the validation score, the test score is only a check.</p>
          <div className="scroll"><table>
            <thead><tr><th scope="col">Choice</th><th scope="col">Value</th><th scope="col">Macro-F1, validation</th><th scope="col">Macro-F1, test</th></tr></thead>
            {axes.map(([axis, values]) => (
              <tbody key={axis}>{Object.entries(values).map(([value, r], i, all) => (
                <tr key={value}>{i === 0 && <th scope="rowgroup" rowSpan={all.length}>{AXES[axis] ?? axis}</th>}
                  <td>{RETRIEVERS[value] ?? VALUES[value] ?? value}</td>
                  <td>{f3(r.val_macro_f1)}</td><td>{f3(r.test_macro_f1)}</td></tr>
              ))}</tbody>
            ))}
          </table></div>
          {same.length > 0 && <p className="small">Not shown because it changes nothing here: {same.join(", ").toLowerCase()}. In this dataset a document is a single sentence.</p>}
        </>
      )}
    </section>
  );
}

const MISTAKES = {
  scifact: [
    { claim: "Statins increase blood cholesterol.", gold: "not enough evidence", answer: "refuted",
      why: "The sentence it used talks about effects of statins that do not depend on cholesterol. It does not say if cholesterol goes up or down, but the system decided anyway." },
    { claim: "Macrolides have no protective effect against myocardial infarction.", gold: "supported", answer: "refuted",
      why: "It used a sentence about another drug, abciximab, that has an effect. The topic is close, but it is not the same medicine." },
    { claim: "NR5A2 does not play a role in development of endometrial tissues.", gold: "refuted", answer: "not enough evidence",
      why: "It read the correct abstract, but this abstract uses two names for the same protein and speaks about decidualization, a change of the endometrium. The system did not make the link." },
  ],
  climate_fever: [
    { claim: "The contribution of waste heat to the global climate is 0.028 W/m2.", gold: "supported", answer: "refuted",
      why: "It also read the correct sentence, but another one convinced it more. That one gives 15 to 50 W/m2, for cities and not for the whole planet." },
    { claim: "Volcanoes Melting West Antarctic Glaciers, Not Global Warming", gold: "supported", answer: "refuted",
      why: "The search did not find the sentences of the annotators. It found one that says global warming melts the ice, which contradicts the claim." },
    { claim: "There is no statistical evidence that global warming is intensifying[…] floods", gold: "not enough evidence", answer: "refuted",
      why: "It used a sentence that links global warming to more heavy rain and coastal flooding. It looks like a good reason to refute the claim, so here the annotators may be too strict." },
  ],
};

/* Is the model right as often as its confidence says? */
function Calibration({ data }) {
  const top = data?.find((c) => c.bin === "0.8-1.0");
  if (!top) return null;
  return (
    <aside className="how">
      <h3>It is too sure of itself</h3>
      <p>
        On {top.n} claims the system is more than 80% confident, with an average of {percent(top.mean_confidence)}. It is right
        on {percent(top.accuracy)} of them. So a high percentage in the demo is not a guarantee.
      </p>
    </aside>
  );
}

function Errors({ data, dataset }) {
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
          <Calibration data={data.calibration} />
          <h3>Three mistakes, explained</h3>
          <div className="mistakes">
            {MISTAKES[dataset].map((m) => (
              <article key={m.claim}>
                <p className="claim-read">{m.claim}</p>
                <p className="small">Correct answer: {m.gold}. Answer of the system: {m.answer}.</p>
                <p>{m.why}</p>
              </article>
            ))}
          </div>
        </>
      )}
    </section>
  );
}
