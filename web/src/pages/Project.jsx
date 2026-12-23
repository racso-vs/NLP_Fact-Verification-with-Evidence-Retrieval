import { REPO } from "../labels.js";

const STEPS = [
  ["Search", "BM25 compares the words of the claim with every document and keeps the 20 closest ones. It is fast, but it only sees shared words."],
  ["Rank again", "A cross-encoder reads the claim and each candidate together, and puts the most relevant ones first. We keep 5 documents."],
  ["Read", "In each document we take the 5 sentences closest to the claim. A DeBERTa model says if each sentence supports, refutes or does not answer the claim."],
  ["Decide", "The most convincing sentence gives the verdict, if its confidence passes a threshold chosen on the validation set. If not, the answer is \"not enough evidence\"."],
];

export default function Project() {
  return (
    <div className="page">
      <h1>The project</h1>
      <p className="lead">
        Checking a claim is two problems in one: you have to find the right passage in thousands of
        documents, and then understand what it says about the claim. We built both parts and measured
        them separately, so we know where an error comes from.
      </p>

      <section aria-label="Video">
        <video className="film" controls preload="metadata" playsInline poster="/video/poster.jpg" width="1280" height="720">
          <source src="/video/fact_verification_explained.mp4" type="video/mp4" />
          <track kind="captions" src="/video/fact_verification_explained.vtt" srcLang="en" label="English" />
        </video>
        <p className="small">The project in three minutes, in English, with subtitles. The voice is synthetic.</p>
      </section>

      <section>
        <h2>How a claim is checked</h2>
        <ol className="steps">
          {STEPS.map(([name, text]) => <li key={name} className="block tint"><h3>{name}</h3><p>{text}</p></li>)}
        </ol>
        <p className="small">
          This website searches with BM25 only, to stay fast on a small server. In our experiments the first step
          combines BM25 and embeddings, so the scores on the results page are not exactly those of this demo.
        </p>
      </section>

      <section className="block">
        <h2>What we did</h2>
        <dl className="done">
          <dt>Prepared two datasets</dt>
          <dd>SciFact and Climate-FEVER do not have the same format. We converted both to one format with the
            same three labels, made fixed splits, and removed 5 duplicated claims, because the same text could
            be in training and in test.</dd>
          <dt>Compared five ways to search</dt>
          <dd>Word matching (BM25), sentence embeddings, two ways to combine them, and the cross-encoder on top.</dd>
          <dt>Trained a verifier</dt>
          <dd>We start from a DeBERTa model that already knows textual inference, and fine-tune it on 8,869 pairs
            of a claim and a sentence. Most of them are difficult negatives: sentences on the same topic that do
            not answer the claim.</dd>
          <dt>Compared it with simple baselines</dt>
          <dd>One always gives the most frequent label, and one only reads the claim, never the evidence. If they
            score well, it means the dataset gives the answer away.</dd>
          <dt>Tested the system in parts</dt>
          <dd>Ablations change one thing at a time. An oracle run gives the correct documents to the verifier, which
            shows how many errors come from the search.</dd>
        </dl>
        <p>The numbers are on the page <a href="#/results">Data and results</a>.</p>
      </section>

      <div className="pair">
      <section className="block">
        <h2>What it cannot do</h2>
        <ul className="plain">
          <li>It does not search the web. A true claim gets "not enough evidence" if our documents do not talk about it.</li>
          <li>The verdict describes the documents, not the truth. "Supported" means that one sentence we found agrees with the claim.</li>
          <li>One strong sentence is enough to decide, so a sentence read out of its context can give a wrong verdict.</li>
          <li>It is often too sure of itself. The percentages in the demo are higher than its real success rate.</li>
          <li>It only works in English, on climate and biomedical claims.</li>
        </ul>
      </section>

      <section className="block tint">
        <h2>Team and code</h2>
        <p>
          Louis Bettelli and Oscar Moulet, for the NLP course 2026 at CentraleSupélec and ESSEC. All the code, the
          configuration files and the results are in{" "}
          <a href={REPO} target="_blank" rel="noreferrer">the GitHub repository</a>.
        </p>
      </section>
      </div>
    </div>
  );
}
