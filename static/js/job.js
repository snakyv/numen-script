"use strict";

/**
 * EventTimeline renders job_events from the SQLite repository.
 *
 * It is deliberately independent from JobPoller: the poller owns the current
 * job status, while this class owns chronological worker activity. Both use the
 * same job id from #jobPanel.
 */
class EventTimeline {
  static ACTIVE_STAGES = new Set([
    "processing",
    "claimed",
    "worker",
    "preparing",
    "validating",
    "model",
    "transcribing",
    "diarization",
    "exporting",
    "finalizing",
  ]);

  static SUCCESS_STAGES = new Set(["completed", "done"]);
  static DANGER_STAGES = new Set(["failed", "traceback", "error"]);

  constructor(jobId) {
    this.jobId = jobId;
    this.root = document.querySelector("[data-job-timeline]");
    this.list = document.getElementById("jobTimelineList");
    this.badge = document.getElementById("jobTimelineBadge");
    this.note = document.getElementById("jobTimelineRefreshNote");
    this.lastSignature = "";

    if (!this.jobId || !this.root || !this.list) {
      return;
    }

    this.captureInitialSignature();
  }

  captureInitialSignature() {
    const ids = Array.from(this.list.querySelectorAll("[data-event-id]"))
      .map((item) => `${item.dataset.eventId || ""}:${item.dataset.eventStage || ""}`)
      .join("|");

    this.lastSignature = ids;
  }

  async refresh() {
    if (!this.jobId || !this.root || !this.list) {
      return;
    }

    const response = await fetch(`/api/jobs/${encodeURIComponent(this.jobId)}/events`, {
      headers: {
        Accept: "application/json",
      },
      cache: "no-store",
    });

    if (!response.ok) {
      throw new Error(`Timeline HTTP ${response.status}`);
    }

    const payload = await response.json();
    const events = Array.isArray(payload.events) ? payload.events : [];
    const signature = events.map((event) => `${event.id || ""}:${event.stage || ""}:${event.timestamp || ""}`).join("|");

    this.updateBadge(payload.status || "unknown");

    if (signature === this.lastSignature) {
      return;
    }

    this.lastSignature = signature;
    this.render(events);
  }

  updateBadge(status) {
    if (!this.badge || !this.root) {
      return;
    }

    const normalized = String(status || "unknown").toLowerCase();
    const isActive = ["queued", "running", "processing"].includes(normalized);
    const isCompleted = ["done", "completed"].includes(normalized);
    const isFailed = normalized === "failed";

    this.badge.classList.toggle("is-live", isActive);
    this.badge.classList.toggle("is-success", isCompleted);
    this.badge.classList.toggle("is-danger", isFailed);

    if (isActive) {
      this.badge.textContent = "Live";
      this.root.classList.add("is-live");
      if (this.note) {
        this.note.textContent = "Updating every few seconds while the job is active.";
      }
      return;
    }

    this.root.classList.remove("is-live");

    if (isCompleted) {
      this.badge.textContent = "Completed";
      if (this.note) {
        this.note.textContent = "Timeline completed. The transcript is ready.";
      }
      return;
    }

    if (isFailed) {
      this.badge.textContent = "Failed";
      if (this.note) {
        this.note.textContent = "Timeline stopped because the job failed.";
      }
      return;
    }

    this.badge.textContent = "Idle";
    if (this.note) {
      this.note.textContent = "Showing the latest stored events.";
    }
  }

  render(events) {
    this.list.replaceChildren();

    if (events.length === 0) {
      this.list.appendChild(this.createEmptyItem());
      return;
    }

    events.forEach((event, index) => {
      this.list.appendChild(this.createEventItem(event, index === events.length - 1));
    });
  }

  createEmptyItem() {
    const item = document.createElement("li");
    item.className = "activity-timeline-empty";
    item.id = "jobTimelineEmpty";

    const dot = document.createElement("span");
    dot.className = "timeline-dot";
    dot.setAttribute("aria-hidden", "true");

    const content = document.createElement("div");
    content.className = "timeline-content";

    const title = document.createElement("strong");
    title.textContent = "No events yet";

    const message = document.createElement("p");
    message.textContent = "The timeline will update as soon as the worker touches this job.";

    content.append(title, message);
    item.append(dot, content);

    return item;
  }

  createEventItem(event, isLast) {
    const stage = String(event.stage || "event").toLowerCase();
    const state = event.state || this.resolveState(stage);

    const item = document.createElement("li");
    item.className = `activity-timeline-item timeline-${state}`;
    item.dataset.eventId = String(event.id || "");
    item.dataset.eventStage = stage;

    if (isLast) {
      item.classList.add("is-latest");
    }

    const dot = document.createElement("span");
    dot.className = "timeline-dot";
    dot.setAttribute("aria-hidden", "true");

    const content = document.createElement("div");
    content.className = "timeline-content";

    const row = document.createElement("div");
    row.className = "timeline-row";

    const title = document.createElement("strong");
    title.textContent = event.stage_label || this.labelForStage(stage);

    const time = document.createElement("time");
    time.dateTime = event.timestamp || "";
    time.textContent = event.timestamp_display || this.formatTimestamp(event.timestamp);

    row.append(title, time);
    content.appendChild(row);

    if (event.is_traceback || stage === "traceback") {
      const details = document.createElement("details");
      details.className = "timeline-details";

      const summary = document.createElement("summary");
      summary.textContent = "Show traceback";

      const pre = document.createElement("pre");
      pre.textContent = event.message || "";

      details.append(summary, pre);
      content.appendChild(details);
    } else {
      const message = document.createElement("p");
      message.textContent = event.message || "";
      content.appendChild(message);
    }

    item.append(dot, content);
    return item;
  }

  resolveState(stage) {
    if (EventTimeline.DANGER_STAGES.has(stage)) {
      return "danger";
    }

    if (EventTimeline.SUCCESS_STAGES.has(stage)) {
      return "success";
    }

    if (EventTimeline.ACTIVE_STAGES.has(stage)) {
      return "active";
    }

    return "neutral";
  }

  labelForStage(stage) {
    return String(stage || "event")
      .replace(/[_-]+/g, " ")
      .replace(/\b\w/g, (letter) => letter.toUpperCase());
  }

  formatTimestamp(timestamp) {
    if (!timestamp) {
      return "—";
    }

    return String(timestamp).replace("T", " ").replace("+00:00", " UTC");
  }
}

/**
 * JobPoller keeps the job detail page alive while the worker processes tasks.
 *
 * It is resilient to temporary network failures, reports state changes via
 * ToastManager, refreshes the Activity Timeline, and reloads the page once when
 * the final transcript becomes available.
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
    this.timeline = this.panel ? new EventTimeline(this.panel.dataset.jobId) : null;

    if (!this.panel || !this.statusEl) {
      return;
    }

    this.updateVisualState(this.lastStatus);
    this.refreshTimeline();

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

      await this.refreshTimeline();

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

      try {
        await this.refreshTimeline();
      } catch (_timelineError) {
        // Keep the main status poll resilient even when the events endpoint is temporarily unavailable.
      }

      this.schedule(this.retryIntervalMs);
    }
  }

  async refreshTimeline() {
    if (!this.timeline) {
      return;
    }

    await this.timeline.refresh();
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
      window.Numen?.toast?.error("The job failed. Check the Activity Timeline for details.");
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

        window.setTimeout(() => window.location.reload(), 850);
      }
    }
  }
}

document.addEventListener("DOMContentLoaded", () => {
  new JobPoller();
});
