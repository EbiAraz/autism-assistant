async function pollJob(jobId) {
  const statusEl = document.getElementById("job-status");
  const msgEl = document.getElementById("job-message");
  const barEl = document.getElementById("job-progress-bar");
  const resultEl = document.getElementById("job-result");

  async function tick() {
    try {
      const res = await fetch(`/api/jobs/${jobId}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (statusEl) statusEl.textContent = data.status;
      if (msgEl) msgEl.textContent = data.message || "";
      if (barEl) barEl.style.width = `${Math.round((data.progress || 0) * 100)}%`;

      if (data.status === "done") {
        if (resultEl) {
          resultEl.innerHTML =
            `<div class="alert alert-ok">Job complete.</div>` +
            (data.result && data.result.output_dir
              ? `<p>Output: <code>${data.result.output_dir || data.result.comparison_dir || ""}</code></p>`
              : "") +
            (data.result && data.result.redirect
              ? `<p><a class="btn" href="${data.result.redirect}">View results</a></p>`
              : `<p><a class="btn" href="/results">Browse results</a></p>`);
        }
        return;
      }
      if (data.status === "error") {
        if (resultEl) {
          resultEl.innerHTML =
            `<div class="alert alert-err">Error: ${data.error || "unknown"}</div>`;
        }
        return;
      }
      setTimeout(tick, 1500);
    } catch (e) {
      if (msgEl) msgEl.textContent = `Poll error: ${e}`;
      setTimeout(tick, 3000);
    }
  }

  tick();
}

document.addEventListener("DOMContentLoaded", () => {
  const root = document.getElementById("job-page");
  if (root && root.dataset.jobId) {
    pollJob(root.dataset.jobId);
  }
});
