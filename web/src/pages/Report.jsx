const PDF = "/report/report.pdf";
const PAGES = Array.from({ length: 10 }, (_, i) => String(i + 1).padStart(2, "0"));

const SURPRISES = [
  ["No evidence needed?", "On Climate-FEVER, a small model that only reads the claim is right as often as our system: 60% of the test claims. The words of a claim already say a lot about its label."],
  ["Right answer, other evidence", "On Climate-FEVER, only 33 of our 62 correct \"supported\" or \"refuted\" answers use a sentence chosen by the annotators. On SciFact it is 123 of 142."],
  ["8 inches is not 16 to 21 cm?", "The system refuted a claim about 8 inches of sea level rise with a sentence that gives 16 to 21 cm, which is 6.3 to 8.3 inches. It does not convert units."],
  ["The first model said \"refuted\" too often", "Before training, it answered \"refuted\" for 181 of the 300 SciFact test claims. Only 64 are really refuted. After training it is 83."],
  ["Finding more does not change the verdict", "The cross-encoder finds more evidence than BM25, but the final answers are not significantly different on either dataset."],
  ["Test claims share documents with training", "168 of the 300 SciFact test claims cite an abstract also cited in training. The system is right on 75% of them, and on 67% of the others."],
];

export default function Report() {
  return (
    <div className="page">
      <div className="report-head">
        <div>
          <h1>Report</h1>
          <p className="lead">Ten pages on the data, the method, the results, the errors and what we found strange.</p>
        </div>
        <p className="report-actions">
          <a className="button" href={PDF} download="fact-verification-report.pdf">Download the PDF</a>
          <a href={PDF} target="_blank" rel="noreferrer">Open in a new tab</a>
        </p>
      </div>
      <section className="block tint">
        <h2>What surprised us</h2>
        <dl className="findings">
          {SURPRISES.map(([title, text]) => <div key={title}><dt>{title}</dt><dd>{text}</dd></div>)}
        </dl>
      </section>
      <section className="sheets" aria-label="Pages of the report">
        {PAGES.map((n) => (
          <img key={n} src={`/report/page-${n}.png`} width="910" height="1286" loading={n !== "01" ? "lazy" : undefined}
            alt={`Page ${Number(n)} of the report. The PDF has the text.`} />
        ))}
      </section>
    </div>
  );
}
