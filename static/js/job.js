"use strict";

/**
 * JobPoller keeps the job detail page alive while the worker processes tasks.
 *
 * It is resilient to temporary network failures, reports state changes via
 * ToastManager, and refreshes the page once when the final transcript becomes
 * available.
 */
class JobPoller {
  static COMPLETED_STATUSES = new Set(["done", "completed"]);
  static FINAL_STATUSES = new Set(["done", "completed", "failed", "cancelled"]);
  static ACTIVE_STATUSES = new Set(["queued", "running", "processing"]);

  constructor({ intervalMs = 2500, retryIntervalMs = 5000 } = {}) {
    this.intervalMs = intervalMs;
    this.retryIntervalMs = retryIntervalMs;

    this.panel = document.getElementById("jobPanel");
    this.statusEl = document.getElementById("jobStatus");
    this.messageEl = document.getElementById("progressMessage");
    this.metaEl = document.getElementById("progressMeta");
    this.spinner = document.getElementById("spinner");
    this.doneActions = document.getElementById("doneActions");
    this.workerHint = document.getElementById("workerHint");
    this.progressCard = document.getElementById("progressCard");

    this.timer = null;
    this.lastStatus = this.statusEl?.textContent.trim() || "unknown";
    this.reloadKey = this.panel ? `numen-job-reloaded-${this.panel.dataset.jobId}` : "";

    if (!this.panel || !this.statusEl) {
      return;
    }

    this.updateVisualState(this.lastStatus);

    if (JobPoller.ACTIVE_STATUSES.has(this.lastStatus)) {
      this.schedule(1000);
    }
  }

  schedule(delay) {
    this.clearTimer();
    this.timer = window.setTimeout(() => this.poll(), delay);
  }

  clearTimer() {
    if (this.timer) {
      window.clearTimeout(this.timer);
      this.timer = null;
    }
  }

  async poll() {
    const jobId = this.panel?.dataset.jobId;

    if (!jobId) {
      return;
    }

    try {
      const response = await fetch(`/jobs/${encodeURIComponent(jobId)}/poll`, {
        headers: {
          Accept: "application/json",
        },
        cache: "no-store",
      });

      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }

      const job = await response.json();
      const nextStatus = this.updateJobView(job);

      if (nextStatus !== this.lastStatus) {
        this.announceStatusChange(nextStatus);
        this.lastStatus = nextStatus;
      }

      if (JobPoller.FINAL_STATUSES.has(nextStatus)) {
        this.handleFinalState(nextStatus);
        return;
      }

      this.schedule(this.intervalMs);
    } catch (error) {
      this.setText(this.messageEl, `Connection issue while polling job status: ${error.message}`);
      window.Numen?.toast?.warning("Trying again in a few seconds.", "Polling paused");
      this.schedule(this.retryIntervalMs);
    }
  }

  updateJobView(job) {
    const status = job.status || "unknown";

    this.setStatus(status);
    this.setText(this.messageEl, job.progress_message || status);
    this.setText(
      this.metaEl,
      `${job.profile || "auto"} · ${job.language || "auto"} · ${job.device || "auto"} · ${job.engine || "profile"}`
    );

    this.updateVisualState(status);

    return status;
  }

  updateVisualState(status) {
    this.setSpinner(status);
    this.updateWorkerHint(status);
    this.updateDoneActions(status);
    this.progressCard?.classList.toggle("is-processing", JobPoller.ACTIVE_STATUSES.has(status));
    this.panel?.classList.toggle("is-processing", JobPoller.ACTIVE_STATUSES.has(status));
  }

  setText(element, value) {
    if (element) {
      element.textContent = value;
    }
  }

  setStatus(status) {
    if (!this.statusEl) {
      return;
    }

    this.statusEl.textContent = status;
    this.statusEl.className = `badge status-${status}`;
  }

  setSpinner(status) {
    if (!this.spinner) {
      return;
    }

    if (JobPoller.FINAL_STATUSES.has(status)) {
      this.spinner.classList.add("stopped");
    } else {
      this.spinner.classList.remove("stopped");
    }
  }

  updateWorkerHint(status) {
    if (!this.workerHint) {
      return;
    }

    this.workerHint.classList.toggle("hidden", status !== "queued");
  }

  updateDoneActions(status) {
    if (!this.doneActions) {
      return;
    }

    this.doneActions.classList.toggle("hidden", !JobPoller.COMPLETED_STATUSES.has(status));
  }

  announceStatusChange(status) {
    if (status === "processing" || status === "running") {
      window.Numen?.toast?.info("Worker started processing this transcription.", "Processing");
      return;
    }

    if (status === "completed" || status === "done") {
      window.Numen?.toast?.success("Transcript is ready.");
      return;
    }

    if (status === "failed") {
      window.Numen?.toast?.error("The job failed. Check the error message on this page.");
    }
  }

  handleFinalState(status) {
    this.clearTimer();

    if (JobPoller.COMPLETED_STATUSES.has(status)) {
      const alreadyReloaded = this.reloadKey && sessionStorage.getItem(this.reloadKey) === "1";

      if (!alreadyReloaded) {
        if (this.reloadKey) {
          sessionStorage.setItem(this.reloadKey, "1");
        }

        window.setTimeout(() => window.location.reload(), 650);
      }
    }
  }
}

document.addEventListener("DOMContentLoaded", () => {
  new JobPoller();
});
