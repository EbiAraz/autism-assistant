function renderBarChart(canvasId, labels, values, label) {
  const el = document.getElementById(canvasId);
  if (!el || typeof Chart === "undefined") return;
  const ctx = el.getContext("2d");
  // Destroy previous instance if any
  if (el._chart) {
    el._chart.destroy();
  }
  el._chart = new Chart(ctx, {
    type: "bar",
    data: {
      labels: labels,
      datasets: [{
        label: label || "Score",
        data: values,
        backgroundColor: "rgba(56, 189, 248, 0.7)",
        borderColor: "rgba(56, 189, 248, 1)",
        borderWidth: 1,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: {
          beginAtZero: true,
          ticks: { color: "#94a3b8" },
          grid: { color: "rgba(51, 65, 85, 0.6)" },
        },
        x: {
          ticks: { color: "#94a3b8" },
          grid: { display: false },
        },
      },
      plugins: {
        legend: { labels: { color: "#e2e8f0" } },
      },
    },
  });
}

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll("[data-chart]").forEach((el) => {
    try {
      const payload = JSON.parse(el.getAttribute("data-chart"));
      renderBarChart(el.id, payload.labels, payload.values, payload.label);
    } catch (e) {
      console.warn("chart parse error", e);
    }
  });
});
