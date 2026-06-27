"use strict";

/**
 * Smart Activity Timeline for job_events.
 *
 * This class uses append-only DOM diffing instead of destructive rerendering.
 * Existing nodes keep their CSS state, newly arrived events are appended with
 * a small entrance animation, and the active event receives a live skeleton.
 */
class EventTimeline {
  static ACTIVE_JOB_STATUSES = new Set(["queued", "running", "processing"]);
  static COMPLETED_JOB_STATUSES = new Set(["done", "completed"]);
  static FAILED_JOB_STATUSES = new Set(["failed", "cancelled"]);

  static ACTIVE_STAGES = new Set([
    "created",
    "queued",
    "claimed",
    "worker",
    "processing",
    "preparing",
    "validating",
    "probe",
    "runtime",
    "model",
    "audio",
    "vad",
    "chunking",
    "chunk_extract",
    "transcribing",
    "chunk_done",
    "postprocess",
    "retry",
    "diarization",
    "summary",
    "exporting",
    "finalizing",
    "metadata",
    "update",
  ]);

  static SUCCESS_STAGES = new Set(["completed", "done"]);
  static DANGER_STAGES = new Set(["failed", "traceback", "error", "cancelled"]);

  constructor(jobId) {
    this.jobId = jobId;
    this.root = document.querySelector("[data-job-timeline]");
    this.list = document.getElementById("jobTimelineList");
    this.badge = document.getElementById("jobTimelineBadge");
    this.note = document.getElementById("jobTimelineRefreshNote");
    this.emptyItem = document.getElementById("jobTimelineEmpty");
    this.lastSignature = "";
    this.nodeByEventId = new Map();

    if (!this.jobId || !this.root || !this.list) {
      return;
    }

    this.indexExistingNodes();
    this.captureInitialSignature();
  }

  indexExistingNodes() {
    this.nodeByEventId.clear();

    this.list.querySelectorAll("[data-event-id]").forEach((node) => {
      const eventId = node.getAttribute("data-event-id");

      if (eventId) {
        this.nodeByEventId.set(eventId, node);
      }
    });
  }

  captureInitialSignature() {
    this.lastSignature = Array.from(this.list.querySelectorAll("[data-event-id]"))
      .map((item) => this.signatureFromElement(item))
      .join("|");
  }

  signatureFromElement(item) {
    return [
      item.getAttribute("data-event-id") || "",
      item.getAttribute("data-event-stage") || "",
      item.getAttribute("data-event-timestamp") || "",
    ].join(":");
  }

  signatureFromEvent(event) {
    return [
      String(event.id || ""),
      String(event.stage || ""),
      String(event.timestamp || ""),
    ].join(":");
  }

  async refresh() {
    if (!this.jobId || !this.root || !this.list) {
      return null;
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
    const status = String(payload.status || "unknown").toLowerCase();
    const signature = events.map((event) => this.signatureFromEvent(event)).join("|");

    this.updateBadge(status);

    if (signature !== this.lastSignature) {
      this.lastSignature = signature;
      this.applyEvents(events, status);
    } else {
      this.updateLiveState(status);
    }

    return payload;
  }

  updateBadge(status) {
    if (!this.badge || !this.root) {
      return;
    }

    const isActive = EventTimeline.ACTIVE_JOB_STATUSES.has(status);
    const isCompleted = EventTimeline.COMPLETED_JOB_STATUSES.has(status);
    const isFailed = EventTimeline.FAILED_JOB_STATUSES.has(status);

    this.badge.classList.toggle("is-live", isActive);
    this.badge.classList.toggle("is-success", isCompleted);
    this.badge.classList.toggle("is-danger", isFailed);
    this.root.classList.toggle("is-live", isActive);
    this.root.classList.toggle("is-completed", isCompleted);
    this.root.classList.toggle("is-failed", isFailed);

    if (isActive) {
      this.badge.textContent = status === "queued" ? "Queued" : "Live";
      this.setNote("Streaming worker events in real time. New steps appear without page reloads.");
      return;
    }

    if (isCompleted) {
      this.badge.textContent = "Completed";
      this.setNote("Timeline completed. The transcript is ready.");
      return;
    }

    if (isFailed) {
      this.badge.textContent = "Failed";
      this.setNote("Timeline stopped because the job failed. Expand traceback events for details.");
      return;
    }

    this.badge.textContent = "Idle";
    this.setNote("Showing the latest stored events.");
  }

  setNote(value) {
    if (this.note) {
      this.note.textContent = value;
    }
  }

  applyEvents(events, status) {
    if (events.length === 0) {
      this.showEmptyState();
      return;
    }

    this.removeEmptyState();

    events.forEach((event) => {
      const eventId = String(event.id || this.fallbackEventId(event));
      let item = this.nodeByEventId.get(eventId);

      if (item) {
        this.updateExistingItem(item, event);
        return;
      }

      item = this.createEventItem(event, { entering: true });
      this.nodeByEventId.set(eventId, item);
      this.list.appendChild(item);

      window.requestAnimationFrame(() => {
        item.classList.add("is-visible");
        item.classList.remove("is-entering");
      });
    });

    this.updateLiveState(status);
  }

  showEmptyState() {
    if (this.emptyItem && this.emptyItem.isConnected) {
      return;
    }

    this.list.appendChild(this.createEmptyItem());
  }

  removeEmptyState() {
    const empty = document.getElementById("jobTimelineEmpty");

    if (empty) {
      empty.remove();
    }
  }

  updateExistingItem(item, event) {
    const stage = String(event.stage || "event").toLowerCase();
    const state = event.state || this.resolveState(stage);

    item.className = `activity-timeline-item timeline-${state}`;
    item.dataset.eventStage = stage;
    item.dataset.eventTimestamp = String(event.timestamp || "");

    const title = item.querySelector("[data-timeline-title]");
    const time = item.querySelector("time");
    const message = item.querySelector("[data-timeline-message]");

    if (title) {
      title.textContent = event.stage_label || this.labelForStage(stage);
    }

    if (time) {
      time.dateTime = event.timestamp || "";
      time.textContent = event.timestamp_display || this.formatTimestamp(event.timestamp);
    }

    if (message && !event.is_traceback && stage !== "traceback") {
      message.textContent = event.message || "";
    }
  }

  updateLiveState(status) {
    if (!this.list) {
      return;
    }

    const items = Array.from(this.list.querySelectorAll(".activity-timeline-item"));
    const isJobActive = EventTimeline.ACTIVE_JOB_STATUSES.has(String(status || "").toLowerCase());
    const latest = items[items.length - 1] || null;

    items.forEach((item) => {
      const isCurrent = isJobActive && item === latest;

      item.classList.toggle("is-latest", item === latest);
      item.classList.toggle("is-current", isCurrent);
      this.setEventSkeleton(item, isCurrent);
    });
  }

  setEventSkeleton(item, shouldShow) {
    const existing = item.querySelector("[data-timeline-skeleton]");

    if (!shouldShow) {
      existing?.remove();
      return;
    }

    if (existing) {
      return;
    }

    const skeleton = document.createElement("div");
    skeleton.className = "timeline-event-skeleton";
    skeleton.dataset.timelineSkeleton = "true";
    skeleton.setAttribute("aria-hidden", "true");

    skeleton.append(document.createElement("span"), document.createElement("span"), document.createElement("span"));

    const content = item.querySelector(".timeline-content");
    content?.appendChild(skeleton);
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
    this.emptyItem = item;

    return item;
  }

  createEventItem(event, { entering = false } = {}) {
    const stage = String(event.stage || "event").toLowerCase();
    const state = event.state || this.resolveState(stage);
    const eventId = String(event.id || this.fallbackEventId(event));

    const item = document.createElement("li");
    item.className = `activity-timeline-item timeline-${state}`;
    item.dataset.eventId = eventId;
    item.dataset.eventStage = stage;
    item.dataset.eventTimestamp = String(event.timestamp || "");

    if (entering) {
      item.classList.add("is-entering");
    }

    const dot = document.createElement("span");
    dot.className = "timeline-dot";
    dot.setAttribute("aria-hidden", "true");

    const content = document.createElement("div");
    content.className = "timeline-content";

    const row = document.createElement("div");
    row.className = "timeline-row";

    const title = document.createElement("strong");
    title.dataset.timelineTitle = "true";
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
      message.dataset.timelineMessage = "true";
      message.textContent = event.message || "";
      content.appendChild(message);
    }

    item.append(dot, content);
    return item;
  }

  fallbackEventId(event) {
    return `${event.timestamp || "no-time"}-${event.stage || "event"}-${event.message || ""}`;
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
 * Final states are now handled without reload: timeline receives a final flush,
 * progress UI morphs into a success state, and actions reveal smoothly.
 */
class JobPoller {
  static COMPLETED_STATUSES = new Set(["done", "completed"]);
  static FINAL_STATUSES = new Set(["done", "completed", "failed", "cancelled"]);
  static ACTIVE_STATUSES = new Set(["queued", "running", "processing"]);

  constructor({ intervalMs = 1800, retryIntervalMs = 5000, finalFlushMs = 900 } = {}) {
    this.intervalMs = intervalMs;
    this.retryIntervalMs = retryIntervalMs;
    this.finalFlushMs = finalFlushMs;

    this.panel = document.getElementById("jobPanel");
    this.statusEl = document.getElementById("jobStatus");
    this.messageEl = document.getElementById("progressMessage");
    this.metaEl = document.getElementById("progressMeta");
    this.spinner = document.getElementById("spinner");
    this.doneActions = document.getElementById("doneActions");
    this.workerHint = document.getElementById("workerHint");
    this.progressCard = document.getElementById("progressCard");
    this.downloads = document.getElementById("doneDownloads");

    this.timer = null;
    this.finalized = false;
    this.lastStatus = this.normalizeStatus(this.statusEl?.textContent || "unknown");
    this.timeline = this.panel ? new EventTimeline(this.panel.dataset.jobId) : null;

    if (!this.panel || !this.statusEl) {
      return;
    }

    this.updateVisualState(this.lastStatus, null);
    this.refreshTimeline().catch(() => {});

    if (JobPoller.ACTIVE_STATUSES.has(this.lastStatus)) {
      this.schedule(900);
    } else if (JobPoller.FINAL_STATUSES.has(this.lastStatus)) {
      this.handleFinalState(this.lastStatus, null, { initial: true });
    }
  }

  normalizeStatus(status) {
    return String(status || "unknown").trim().toLowerCase();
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
        await this.handleFinalState(nextStatus, job);
        return;
      }

      this.schedule(this.intervalMs);
    } catch (error) {
      this.setText(this.messageEl, `Connection issue while polling job status: ${error.message}`);
      window.Numen?.toast?.warning("Trying again in a few seconds.", "Polling paused");

      try {
        await this.refreshTimeline();
      } catch (_timelineError) {
        // Keep status polling resilient even when the events endpoint is temporarily unavailable.
      }

      this.schedule(this.retryIntervalMs);
    }
  }

  async refreshTimeline() {
    if (!this.timeline) {
      return null;
    }

    return this.timeline.refresh();
  }

  updateJobView(job) {
    const status = this.normalizeStatus(job.status || "unknown");

    this.setStatus(status);
    this.setText(this.messageEl, job.progress_message || status);
    this.setText(
      this.metaEl,
      `${job.profile || "auto"} · ${job.language || "auto"} · ${job.device || "auto"} · ${job.engine || "profile"}`
    );

    this.updateVisualState(status, job);

    return status;
  }

  updateVisualState(status, job) {
    const isActive = JobPoller.ACTIVE_STATUSES.has(status);
    const isCompleted = JobPoller.COMPLETED_STATUSES.has(status);
    const isFailed = status === "failed" || status === "cancelled";

    this.setSpinner(status);
    this.updateWorkerHint(status);
    this.updateDoneActions(status, job);

    this.progressCard?.classList.toggle("is-processing", isActive);
    this.progressCard?.classList.toggle("is-completed", isCompleted);
    this.progressCard?.classList.toggle("is-failed", isFailed);
    this.panel?.classList.toggle("is-processing", isActive);
    this.panel?.classList.toggle("is-completed", isCompleted);
    this.panel?.classList.toggle("is-failed", isFailed);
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

    const isFinal = JobPoller.FINAL_STATUSES.has(status);
    const isCompleted = JobPoller.COMPLETED_STATUSES.has(status);
    const isFailed = status === "failed" || status === "cancelled";

    this.spinner.classList.toggle("stopped", isFinal);
    this.spinner.classList.toggle("is-success", isCompleted);
    this.spinner.classList.toggle("is-error", isFailed);
    this.spinner.setAttribute("aria-label", isCompleted ? "Completed" : isFailed ? "Failed" : "Processing");
  }

  updateWorkerHint(status) {
    if (!this.workerHint) {
      return;
    }

    const shouldShow = status === "queued";

    if (shouldShow) {
      this.workerHint.classList.remove("is-dismissing", "hidden");
      this.workerHint.setAttribute("aria-hidden", "false");
      return;
    }

    if (!this.workerHint.classList.contains("hidden")) {
      this.workerHint.classList.add("is-dismissing");
      this.workerHint.setAttribute("aria-hidden", "true");

      window.setTimeout(() => {
        if (this.workerHint?.classList.contains("is-dismissing")) {
          this.workerHint.classList.add("hidden");
        }
      }, 260);
    }
  }

  updateDoneActions(status, job) {
    if (!this.doneActions) {
      return;
    }

    const isCompleted = JobPoller.COMPLETED_STATUSES.has(status);

    this.doneActions.classList.toggle("is-revealed", isCompleted);
    this.doneActions.setAttribute("aria-hidden", isCompleted ? "false" : "true");

    if (isCompleted && job) {
      this.populateDownloadActions(job);
    }
  }

  populateDownloadActions(job) {
    if (!this.downloads || !job || !job.files || typeof job.files !== "object") {
      return;
    }

    const existing = new Set(Array.from(this.downloads.querySelectorAll("[data-download-kind]")).map((node) => node.dataset.downloadKind));

    Object.keys(job.files).sort().forEach((kind) => {
      if (!kind || existing.has(kind)) {
        return;
      }

      const link = document.createElement("a");
      link.className = "button";
      link.href = `/downloads/${encodeURIComponent(job.id)}/${encodeURIComponent(kind)}`;
      link.dataset.downloadKind = kind;
      link.textContent = kind;
      this.downloads.appendChild(link);
    });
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

  async handleFinalState(status, job, { initial = false } = {}) {
    this.clearTimer();

    if (this.finalized && !initial) {
      return;
    }

    this.finalized = true;
    this.updateVisualState(status, job);

    await this.refreshTimeline().catch(() => null);

    // The worker updates the job row before writing the final event. A short
    // delayed flush captures that last event without a hard page reload.
    window.setTimeout(() => {
      this.refreshTimeline().catch(() => null);
    }, this.finalFlushMs);

    if (JobPoller.COMPLETED_STATUSES.has(status)) {
      this.setText(this.messageEl, "Completed. Transcript is ready.");
    }
  }
}

function bootJobPage() {
  if (window.NumenJobPoller) {
    return;
  }

  window.NumenJobPoller = new JobPoller();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", bootJobPage, { once: true });
} else {
  bootJobPage();
}
