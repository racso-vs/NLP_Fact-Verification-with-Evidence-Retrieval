import { useEffect, useRef, useState } from "react";
import { checkClaim } from "../api.js";
import { CLASS, LABELS, percent, STANCE, VERDICT } from "../labels.js";

export default function Demo({ config, configError }) {
  const [claim, setClaim] = useState("");
  const [dataset, setDataset] = useState(null);
  const [answer, setAnswer] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const resultRef = useRef(null);
  const chosen = dataset ?? config?.datasets[0].id;

  useEffect(() => {
    if (answer) resultRef.current?.scrollIntoView({ block: "start", behavior: "smooth" });
  }, [answer]);

  async function run(text, set, gold) {
    if (!text.trim()) return setError("Type a claim first, or choose an example.");
    setBusy(true);
    setError(null);
    setAnswer(null);
    try {
      setAnswer({ claim: text.trim(), gold, ...(await checkClaim(text, set)) });
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  function tryExample(example) {
    setClaim(example.claim);
    setDataset(example.dataset);
    run(example.claim, example.dataset, example.gold_label);
  }

  return (
    <>
      <section className="ask">
        <h1>What does the evidence say about this claim?</h1>
        <p className="lead">
          Write one statement. The system searches a collection of documents, reads the closest
          sentences, and shows you which ones support or refute it.
        </p>
        <form onSubmit={(e) => { e.preventDefault(); run(claim, chosen); }}>
          <label htmlFor="claim">Claim</label>
          <textarea id="claim" rows={2} value={claim} maxLength={config?.max_chars ?? 500}
            placeholder="Sea level rise is caused by melting ice."
            onChange={(e) => setClaim(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); if (!busy) run(claim, chosen); }
            }} />
          <div className="form-row">
            <fieldset disabled={!config}>
              <legend>Search in</legend>
              {(config?.datasets ?? []).map((d) => (
                <label key={d.id} className="choice">
                  <input type="radio" name="dataset" checked={chosen === d.id} onChange={() => setDataset(d.id)} />
                  <span><strong>{d.name}</strong> {d.n_documents.toLocaleString("en")} {d.source}</span>
                </label>
              ))}
            </fieldset>
            <button type="submit" disabled={busy || !config}>{busy ? "Checking…" : "Check the claim"}</button>
          </div>
        </form>
        {busy && <p className="waiting" role="status">Searching and reading. On our small online server this can take up to 40 seconds for a biomedical claim.</p>}
        {(error || configError) && <p className="error" role="alert">{error || configError}</p>}

      </section>
      {config && (
        <section className="examples" aria-label="Example claims">
          {config.datasets.map((d) => (
            <div key={d.id} className="block tint">
              <h2>Try a {d.name.toLowerCase()} claim</h2>
              <ul>
                {config.examples.filter((e) => e.dataset === d.id).map((e) => (
                  <li key={e.claim}><button type="button" disabled={busy} onClick={() => tryExample(e)}>{e.claim}</button></li>
                ))}
              </ul>
            </div>
          ))}
        </section>
      )}
      <div aria-live="polite" ref={resultRef} className="answer-anchor">
        {answer && <Answer answer={answer} model={config?.model} />}
      </div>
    </>
  );
}

// The document with the decisive sentence comes first, the others keep the order of the search.
const isDecisive = (doc) => Number(doc.sentences.some((s) => s.decisive));

function reason({ label, probs, threshold }) {
  const strongest = Math.max(probs.SUPPORTS, probs.REFUTES);
  if (label === "NOT_ENOUGH_INFO") {
    return `No sentence is convincing enough. The strongest one reaches ${percent(strongest)}, and the system needs ${percent(threshold)} to decide.`;
  }
  return `The most convincing sentence ${STANCE[label]} the claim with ${percent(strongest)} confidence. The system needs ${percent(threshold)} to decide.`;
}

function Answer({ answer, model }) {
  const { retrieval, verification } = answer.timing_ms;
  return (
    <section className="answer">
      <div className={`verdict block ${CLASS[answer.label]}`}>
        <p className="claim-read">{answer.claim}</p>
        <h2>{VERDICT[answer.label]}</h2>
        <p>{reason(answer)}</p>
        <dl className="probs">
          {LABELS.map((l) => (
            <div key={l}>
              <dt>{STANCE[l]}</dt>
              <dd><span className={`bar ${CLASS[l]}`} style={{ width: `${answer.probs[l] * 100}%` }} /></dd>
              <dd className="num">{percent(answer.probs[l])}</dd>
            </div>
          ))}
        </dl>
        {answer.gold && (
          <p className="gold">
            This example comes from our test set. The annotators of the dataset answered{" "}
            <strong>{VERDICT[answer.gold].toLowerCase()}</strong>
            {answer.gold === answer.label ? ", like the system." : ", so the system is wrong here."}
          </p>
        )}
        <p className="small">
          {answer.n_sentences_read} sentences read in {((retrieval + verification) / 1000).toFixed(1)} s
          {model && ` by ${model.fine_tuned ? "our fine-tuned verifier" : "the base model, before our fine-tuning"}`}.
        </p>
      </div>
      <div className="evidence">
        <h3>What the system read</h3>
        <p className="small">The note next to each sentence is the opinion of the model on this sentence alone.</p>
        {[...answer.documents].sort((a, b) => isDecisive(b) - isDecisive(a)).map((d) => <Document key={d.doc_id} doc={d} />)}
      </div>
    </section>
  );
}

function Document({ doc }) {
  const [full, setFull] = useState(false);
  const hidden = doc.sentences.filter((s) => !s.probs).length;
  return (
    <article className="doc block">
      <h4>{doc.url ? <a href={doc.url} target="_blank" rel="noreferrer">{doc.title || doc.doc_id}</a> : doc.title}</h4>
      {doc.sentences.map((s, i) => {
        if (!s.probs) return full ? <p key={i} className="unread">{s.text}</p> : null;
        const best = s.probs.indexOf(Math.max(...s.probs));
        const label = LABELS[best];
        return (
          <div key={i} className={`sentence ${CLASS[label]}${s.decisive ? " decisive" : ""}`}>
            <p>{label === "NOT_ENOUGH_INFO" ? s.text : <mark>{s.text}</mark>}</p>
            <p className="note">{STANCE[label]} {percent(s.probs[best])}{s.decisive && <span>used for the verdict</span>}</p>
          </div>
        );
      })}
      {hidden > 0 && (
        <button type="button" className="link" aria-expanded={full} onClick={() => setFull(!full)}>
          {full ? "Show only the sentences read" : `Show the full abstract (${hidden} more sentence${hidden > 1 ? "s" : ""})`}
        </button>
      )}
    </article>
  );
}
