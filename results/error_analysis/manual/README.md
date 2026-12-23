# Manual error categories

60 errors each: `annotation_oscar.csv` and `annotation_louis.csv`. Fill `manual_category`
with one code below and add a short `notes` sentence for the most interesting cases.
Do not run `make errors` on these files: it only rewrites `errors_sample.csv`.

`gold_evidence_text` is the annotated evidence. `evidence_text` is only the first passage
returned by the system, cut at 300 characters, not everything the model read.

| Code | Use it when |
|---|---|
| `retrieval` | the needed evidence was not found |
| `negation_direction` | a negation or the direction of an effect is read wrongly (increases / decreases) |
| `numbers` | a number, unit, date or comparison is missed |
| `scope` | the claim is more general or more specific than the evidence (population, condition, certainty) |
| `domain_knowledge` | needs a synonym, an abbreviation or scientific background |
| `multi_sentence` | needs several sentences or documents combined |
| `topic_overlap` | same topic but says nothing about the claim, and the model still decides |
| `claim_unclear` | the claim is vague, rhetorical or not self-contained |
| `annotation_issue` | the gold label looks wrong or debatable |
| `other` | none of the above (explain in `notes`) |

Before splitting up, label the same 5 to 10 rows together so you use the codes the same way.
Adapt the list if a new pattern shows up, and keep both files consistent.
