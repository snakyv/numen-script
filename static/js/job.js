const panel = document.getElementById("jobPanel");
const statusEl = document.getElementById("jobStatus");
const messageEl = document.getElementById("progressMessage");
const metaEl = document.getElementById("progressMeta");
const spinner = document.getElementById("spinner");
const doneActions = document.getElementById("doneActions");

const COMPLETED_STATUSES = new Set(["done", "completed"]);
const FINAL_STATUSES = new Set(["done", "completed", "failed", "cancelled"]);

async function pollJob() {
  if (!panel) {
    return;
  }

  const jobId = panel.dataset.jobId;
  const response = await fetch(`/jobs/${jobId}/poll`);

  if (!response.ok) {
    return;
  }

  const job = await response.json();

  statusEl.textContent = job.status;
  statusEl.className = `badge status-${job.status}`;

  messageEl.textContent = job.progress_message || job.status;
  metaEl.textContent = `${job.profile} · ${job.language} · ${job.device} · ${job.engine}`;

  if (FINAL_STATUSES.has(job.status)) {
    spinner.classList.add("stopped");

    if (COMPLETED_STATUSES.has(job.status)) {
      doneActions.classList.remove("hidden");
      window.location.reload();
    }

    return;
  }

  setTimeout(pollJob, 2500);
}

if (panel && !FINAL_STATUSES.has(statusEl.textContent.trim())) {
  setTimeout(pollJob, 1000);
} else if (spinner) {
  spinner.classList.add("stopped");
}
