export const LABELS = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"];
export const VERDICT = { SUPPORTS: "Supported", REFUTES: "Refuted", NOT_ENOUGH_INFO: "Not enough evidence" };
export const STANCE = { SUPPORTS: "supports", REFUTES: "refutes", NOT_ENOUGH_INFO: "neutral" };
export const CLASS = { SUPPORTS: "supports", REFUTES: "refutes", NOT_ENOUGH_INFO: "neutral" };
export const REPO = "https://github.com/racso-vs/NLP_Fact-Verification-with-Evidence-Retrieval";
// A probability is never shown as certain: 0.998 is "over 99%", not "100%".
export const percent = (x) => (x > 0.99 && x < 1 ? "over 99%" : x > 0 && x < 0.01 ? "under 1%" : `${Math.round(x * 100)}%`);
