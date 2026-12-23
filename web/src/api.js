// Calls to the Python server. Every error becomes a sentence that can be shown to the user.
async function request(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("The server does not answer. Check that it is running, then try again.");
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = typeof body?.detail === "string" ? body.detail : null;
    throw new Error(detail || `The server answered with an error (${response.status}). Try again.`);
  }
  return body;
}

export const getConfig = () => request("/api/config");
export const getResults = () => request("/api/results");
export const checkClaim = (claim, dataset) =>
  request("/api/check", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ claim, dataset }),
  });
