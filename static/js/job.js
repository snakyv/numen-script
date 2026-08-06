"use strict";

/**
 * Smart Activity Timeline for job_events.
 *
 * This class uses append-only DOM diffing instead of destructive rerendering.
 * Existing nodes keep their CSS state, newly arrived events are appended with
 * a small entrance animation, and the active event receives a live skeleton.
 */
class EventTimeline {
  static ACTIVE_JOB_STATUSES = new Set(["queued", "running", "cancelling", "processing"]);
  static COMPLETED_JOB_STATUSES = new Set(["done", "completed"]);
  static CANCELLED_JOB_STATUSES = new Set(["cancelled"]);
  static FAILED_JOB_STATUSES = new Set(["failed"]);

  static STAGE_LABELS = {
    created: "Queued",
    queued: "Queued",
    worker: "Worker started",
    claimed: "Claimed by worker",
    processing: "Processing",
    preparing: "Preparing runtime",
    validating: "Validating media",
    probe: "Inspecting media",
    runtime: "Preparing runtime",
    model: "Loading model",
    audio: "Preparing audio",
    vad: "Detecting speech",
    chunking: "Planning chunks",
    transcribing: "Transcribing audio",
    progress: "Transcribing audio",
    chunk_done: "Chunk completed",
    postprocess: "Post-processing",
    retry: "Confidence retry",
    diarization: "Speaker diarization",
    summary: "Building summary",
    finalizing: "Finalizing transcript",
    exporting: "Saving exports",
    metadata: "Metadata updated",
    update: "Updated",
    completed: "Completed",
    done: "Completed",
    cancelled: "Cancelled",
    failed: "Failed",
    traceback: "Traceback",
  };

  static STAGE_PROGRESS = {
    created: 2,
    queued: 4,
    worker: 8,
    processing: 10,
    preparing: 14,
    validating: 16,
    probe: 20,
    runtime: 24,
    model: 30,
    audio: 34,
    vad: 38,
    chunking: 42,
    transcribing: 48,
    progress: 48,
    chunk_done: 50,
    postprocess: 86,
    retry: 88,
    diarization: 92,
    summary: 94,
    finalizing: 96,
    exporting: 98,
    cancelled: 0,
    completed: 100,
    done: 100,
  };

  constructor(jobId) {
    this.jobId = jobId;
    this.root = document.querySelector("[data-job-timeline]");
    this.panel = document.getElementById("jobPanel");

    this.heroTitle = document.getElementById("timelineCurrentStage");
    this.heroMessage = document.getElementById("timelineCurrentMessage");
    this.progressFill = document.getElementById("timelineProgressFill");
    this.progressValue = document.getElementById("timelineProgressValue");
    this.elapsedValue = document.getElementById("timelineElapsedValue");
    this.etaValue = document.getElementById("timelineEtaValue");
    this.compactList = document.getElementById("compactTimelineList");
    this.badge = document.getElementById("jobTimelineBadge");
    this.note = document.getElementById("jobTimelineRefreshNote");
    this.fullLogButton = document.getElementById("viewFullLogButton");
    this.seedScript = document.getElementById("jobTimelineSeed");

    this.jobCreatedAt = this.parseDate(this.root?.dataset.jobCreatedAt || this.panel?.dataset.jobCreatedAt || "");
    this.status = this.normalizeStatus(this.root?.dataset.jobStatus || this.panel?.dataset.jobStatus || "unknown");
    this.events = [];
    this.lastSignature = "";
    this.nodeByGroupKey = new Map();
    this.timerId = null;
    this.currentProgress = null;

    if (!this.jobId || !this.root || !this.compactList) {
      return;
    }

    this.events = this.readSeedEvents();
    this.lastSignature = this.signatureFromEvents(this.events);
    this.bindEvents();
    this.applyEvents(this.events, this.status, { initial: true });
    this.startLiveTimer();
  }

  bindEvents() {
    this.fullLogButton?.addEventListener("click", () => this.openFullLogModal());
  }

  readSeedEvents() {
    if (!this.seedScript?.textContent?.trim()) {
      return [];
    }

    try {
      const parsed = JSON.parse(this.seedScript.textContent);
      return Array.isArray(parsed) ? parsed : [];
    } catch (_error) {
      return [];
    }
  }

  normalizeStatus(status) {
    return String(status || "unknown").trim().toLowerCase();
  }

  async refresh() {
    if (!this.jobId || !this.root) {
      return null;
    }

    const response = await fetch(`/api/jobs/${encodeURIComponent(this.jobId)}/events?limit=500`, {
      headers: { Accept: "application/json" },
      cache: "no-store",
    });

    if (!response.ok) {
      throw new Error(`Timeline HTTP ${response.status}`);
    }

    const payload = await response.json();
    const events = Array.isArray(payload.events) ? payload.events : [];
    const status = this.normalizeStatus(payload.status || "unknown");
    const signature = this.signatureFromEvents(events);

    this.status = status;
    this.root.dataset.jobStatus = status;
    this.updateBadge(status);

    if (signature !== this.lastSignature) {
      this.lastSignature = signature;
      this.events = events;
      this.applyEvents(events, status);
    } else {
      this.updateHero(events, status);
      this.updateCompactLiveState(status);
    }

    this.updateLiveTimer();
    return payload;
  }

  signatureFromEvents(events) {
    return events
      .map((event) => [event.id ?? "", event.stage ?? "", event.message ?? "", event.timestamp ?? ""].join("::"))
      .join("|");
  }

  applyEvents(events, status, { initial = false } = {}) {
    this.updateBadge(status);
    this.updateHero(events, status);
    this.renderCompactGroups(events, status, { initial });
    this.updateLiveTimer();
  }

  updateBadge(status) {
    if (!this.badge || !this.root) {
      return;
    }

    const isActive = EventTimeline.ACTIVE_JOB_STATUSES.has(status);
    const isCompleted = EventTimeline.COMPLETED_JOB_STATUSES.has(status);
    const isCancelled = EventTimeline.CANCELLED_JOB_STATUSES.has(status);
    const isFailed = EventTimeline.FAILED_JOB_STATUSES.has(status);

    this.badge.classList.toggle("is-live", isActive);
    this.badge.classList.toggle("is-success", isCompleted);
    this.badge.classList.toggle("is-danger", isFailed);
    this.badge.classList.toggle("is-muted", isCancelled);
    this.root.classList.toggle("is-live", isActive);
    this.root.classList.toggle("is-completed", isCompleted);
    this.root.classList.toggle("is-failed", isFailed);
    this.root.classList.toggle("is-cancelled", isCancelled);

    if (isActive) {
      this.badge.textContent = status === "queued" ? "Queued" : "Live";
      this.setNote("Showing a compact live activity monitor. Full raw logs stay available on demand.");
    } else if (isCompleted) {
      this.badge.textContent = "Completed";
      this.setNote("Completed without a page reload. Full job log is still available.");
    } else if (isCancelled) {
      this.badge.textContent = "Cancelled";
      this.setNote("Cancelled by user. The full log is preserved for audit and retry remains available.");
    } else if (isFailed) {
      this.badge.textContent = "Failed";
      this.setNote("Processing stopped. Open the full log to inspect failure details and traceback.");
    } else {
      this.badge.textContent = "Idle";
      this.setNote("Showing the latest stored job activity.");
    }
  }

  setNote(value) {
    if (this.note) {
      this.note.textContent = value;
    }
  }

  updateHero(events, status) {
    const latest = this.latestMeaningfulEvent(events);
    const progress = this.extractProgress(events);
    this.currentProgress = progress;

    const title = this.titleForHero(latest, status, progress);
    const message = this.messageForHero(latest, status, progress);
    const percent = this.progressPercent(latest, status, progress);

    this.setText(this.heroTitle, title);
    this.setText(this.heroMessage, message);
    this.setText(this.progressValue, this.progressValueText(status, progress, percent));

    if (this.progressFill) {
      const normalizedPercent = Math.max(0, Math.min(100, percent));

      this.progressFill.style.transform = `scaleX(${normalizedPercent / 100})`;
      this.progressFill.parentElement?.setAttribute(
        "aria-valuenow",
        String(Math.round(normalizedPercent))
      );
    }
  }

  latestMeaningfulEvent(events) {
    if (!events.length) {
      return null;
    }

    const nonTraceback = [...events].reverse().find((event) => String(event.stage || "").toLowerCase() !== "traceback");
    return nonTraceback || events[events.length - 1];
  }

  titleForHero(event, status, progress) {
    if (EventTimeline.COMPLETED_JOB_STATUSES.has(status)) {
      return "Transcript is ready";
    }

    if (EventTimeline.CANCELLED_JOB_STATUSES.has(status)) {
      return "Job cancelled";
    }

    if (EventTimeline.FAILED_JOB_STATUSES.has(status)) {
      return "Processing stopped";
    }

    if (progress?.total) {
      return "Transcribing audio";
    }

    if (!event) {
      return status === "queued" ? "Waiting for worker" : "Preparing job";
    }

    return event.stage_label || EventTimeline.STAGE_LABELS[this.stageOf(event)] || this.humanizeStage(this.stageOf(event));
  }

  messageForHero(event, status, progress) {
    if (EventTimeline.COMPLETED_JOB_STATUSES.has(status)) {
      return "All processing stages have completed. You can open the editor or download exports.";
    }

    if (EventTimeline.CANCELLED_JOB_STATUSES.has(status)) {
      return event?.message || "This job was cancelled by the user. Retry is available if you want to queue it again.";
    }

    if (EventTimeline.FAILED_JOB_STATUSES.has(status)) {
      return event?.message || "The worker reported a failure. Open the full log for details.";
    }

    if (progress?.total) {
      return `Processing chunk ${progress.current} of ${progress.total}. New transcript data is being assembled in the background.`;
    }

    if (!event) {
      return "The timeline will start as soon as the local worker claims this job.";
    }

    return event.message || "Worker is preparing the next stage.";
  }

  progressPercent(event, status, progress) {
    if (EventTimeline.COMPLETED_JOB_STATUSES.has(status)) {
      return 100;
    }

    if (progress?.total) {
      // Transcription usually lives in the middle of the pipeline. Map chunk progress
      // into 44–84% so post-processing, diarization and exporting still have room.
      const chunkRatio = progress.total > 0 ? progress.current / progress.total : 0;
      return 44 + chunkRatio * 40;
    }

    const stage = event ? this.stageOf(event) : status;
    return EventTimeline.STAGE_PROGRESS[stage] ?? (EventTimeline.ACTIVE_JOB_STATUSES.has(status) ? 12 : 0);
  }

  progressValueText(status, progress, percent) {
    if (EventTimeline.COMPLETED_JOB_STATUSES.has(status)) {
      return "100%";
    }

    if (EventTimeline.CANCELLED_JOB_STATUSES.has(status) || EventTimeline.FAILED_JOB_STATUSES.has(status)) {
      return "Stopped";
    }

    if (progress?.total) {
      return `${progress.current}/${progress.total} chunks`;
    }

    return `${Math.round(percent)}%`;
  }

  renderCompactGroups(events, status, { initial = false } = {}) {
    const groups = this.compactGroups(events).slice(-4);
    const activeKey = EventTimeline.ACTIVE_JOB_STATUSES.has(status) && groups.length ? groups[groups.length - 1].key : null;
    const visibleKeys = new Set(groups.map((group) => group.key));

    if (!groups.length) {
      this.ensureEmptyState();
    } else {
      this.removeCompactEmptyState();
    }

    groups.forEach((group) => {
      let node = this.nodeByGroupKey.get(group.key);
      const isNew = !node;

      if (!node) {
        node = this.createCompactItem(group);
        this.nodeByGroupKey.set(group.key, node);
        this.compactList.appendChild(node);
      } else {
        this.updateCompactItem(node, group);
        this.compactList.appendChild(node);
      }

      node.classList.toggle("is-current", group.key === activeKey);
      node.classList.toggle("is-final", EventTimeline.COMPLETED_JOB_STATUSES.has(status));

      if (isNew && !initial) {
        node.classList.add("is-entering");
        window.requestAnimationFrame(() => {
          node.classList.add("is-visible");
          node.classList.remove("is-entering");
        });
      } else {
        node.classList.add("is-visible");
      }
    });

    Array.from(this.nodeByGroupKey.entries()).forEach(([key, node]) => {
      if (!visibleKeys.has(key)) {
        node.classList.add("is-collapsing");
        window.setTimeout(() => node.remove(), 180);
        this.nodeByGroupKey.delete(key);
      }
    });

    this.updateCompactLiveState(status);
  }

  compactGroups(events) {
    const result = [];

    events.forEach((event) => {
      const stage = this.compactStage(event);
      const state = event.state || this.resolveState(stage);
      const previous = result[result.length - 1];

      if (previous && previous.stage === stage) {
        previous.count += 1;
        previous.latest = event;
        previous.state = state;
        previous.endTimestamp = event.timestamp || previous.endTimestamp;
        previous.message = this.compactMessage(event);
        previous.hasTraceback = previous.hasTraceback || Boolean(event.is_traceback || stage === "traceback");
        return;
      }

      result.push({
        key: `${stage}-${event.id || event.timestamp || result.length}`,
        stage,
        state,
        count: 1,
        first: event,
        latest: event,
        startTimestamp: event.timestamp || "",
        endTimestamp: event.timestamp || "",
        message: this.compactMessage(event),
        hasTraceback: Boolean(event.is_traceback || stage === "traceback"),
      });
    });

    return result;
  }

  compactStage(event) {
    const stage = this.stageOf(event);

    // Keep chunk-level telemetry visually compact. The exact chunk count still
    // feeds ETA/progress parsing, while the compact list shows one transcription row.
    if (["progress", "chunk_done"].includes(stage)) {
      return "transcribing";
    }

    return stage;
  }

  compactMessage(event) {
    const stage = this.stageOf(event);
    const progress = this.parseProgressFromMessage(event.message || "");

    if (progress) {
      return `Chunk ${progress.current} of ${progress.total} is being processed.`;
    }

    if (stage === "chunk_done") {
      const parsed = this.parseChunkDone(event.message || "");
      if (parsed) {
        return `Chunk ${parsed.current} of ${parsed.total} completed${parsed.segments !== null ? ` with ${parsed.segments} segment(s)` : ""}.`;
      }
    }

    return event.message || "Stage updated.";
  }

  createCompactItem(group) {
    const item = document.createElement("li");
    item.className = `compact-timeline-item timeline-${group.state}`;
    item.dataset.groupKey = group.key;
    item.dataset.stage = group.stage;

    const marker = document.createElement("span");
    marker.className = "compact-timeline-marker";
    marker.setAttribute("aria-hidden", "true");

    const body = document.createElement("div");
    body.className = "compact-timeline-body";

    const row = document.createElement("div");
    row.className = "compact-timeline-row";

    const title = document.createElement("strong");
    title.dataset.compactTitle = "true";

    const meta = document.createElement("span");
    meta.className = "compact-timeline-time";
    meta.dataset.compactTime = "true";

    row.append(title, meta);

    const message = document.createElement("p");
    message.dataset.compactMessage = "true";

    const footer = document.createElement("div");
    footer.className = "compact-timeline-footer";

    const badge = document.createElement("span");
    badge.className = "compact-update-badge";
    badge.dataset.compactUpdates = "true";

    footer.appendChild(badge);
    body.append(row, message, footer);
    item.append(marker, body);

    this.updateCompactItem(item, group);
    return item;
  }

  updateCompactItem(item, group) {
    item.className = `compact-timeline-item timeline-${group.state}`;
    item.dataset.stage = group.stage;

    const title = item.querySelector("[data-compact-title]");
    const time = item.querySelector("[data-compact-time]");
    const message = item.querySelector("[data-compact-message]");
    const updates = item.querySelector("[data-compact-updates]");

    this.setText(title, EventTimeline.STAGE_LABELS[group.stage] || this.humanizeStage(group.stage));
    this.setText(time, this.shortTime(group.endTimestamp || group.startTimestamp));
    this.setText(message, group.message || "Stage updated.");

    if (updates) {
      const extra = Math.max(0, group.count - 1);
      updates.textContent = extra > 0 ? `+${extra} updates` : "Latest";
      updates.classList.toggle("is-muted", extra === 0);
    }
  }

  updateCompactLiveState(status) {
    if (!this.compactList) {
      return;
    }

    const items = Array.from(this.compactList.querySelectorAll(".compact-timeline-item"));
    const active = EventTimeline.ACTIVE_JOB_STATUSES.has(status);
    const latest = items[items.length - 1] || null;

    items.forEach((item) => {
      item.classList.toggle("is-current", active && item === latest);
    });
  }

  ensureEmptyState() {
    if (this.compactList.querySelector("[data-compact-empty]")) {
      return;
    }

    const item = document.createElement("li");
    item.className = "compact-timeline-empty";
    item.dataset.compactEmpty = "true";
    item.innerHTML = "<strong>No activity yet</strong><p>The worker has not written events for this job yet.</p>";
    this.compactList.appendChild(item);
  }

  removeCompactEmptyState() {
    this.compactList.querySelector("[data-compact-empty]")?.remove();
  }

  openFullLogModal() {
    const content = document.createElement("div");
    content.className = "full-log-modal-content";

    const list = document.createElement("ol");
    list.className = "full-log-list";

    if (!this.events.length) {
      const empty = document.createElement("li");
      empty.className = "full-log-empty";
      empty.textContent = "No events have been recorded yet.";
      list.appendChild(empty);
    } else {
      this.events.forEach((event) => list.appendChild(this.createFullLogItem(event)));
    }

    content.appendChild(list);

    if (window.Numen?.modal?.open) {
      window.Numen.modal.open({
        title: "Full job log",
        description: "Raw worker events from SQLite. Compact view stays optimized; full details are rendered only when needed.",
        content,
        confirmLabel: "Close",
        cancelLabel: "Dismiss",
        size: "lg",
        onConfirm: () => true,
      });
      return;
    }

    // Fallback for pages where the global modal runtime is unavailable.
    const fallback = window.open("", "_blank", "noopener,noreferrer");
    if (fallback) {
      fallback.document.write(`<pre>${this.escapeHtml(JSON.stringify(this.events, null, 2))}</pre>`);
      fallback.document.close();
    }
  }

  createFullLogItem(event) {
    const stage = this.stageOf(event);
    const item = document.createElement("li");
    item.className = `full-log-item timeline-${event.state || this.resolveState(stage)}`;

    const header = document.createElement("div");
    header.className = "full-log-header";

    const title = document.createElement("strong");
    title.textContent = event.stage_label || EventTimeline.STAGE_LABELS[stage] || this.humanizeStage(stage);

    const time = document.createElement("time");
    time.dateTime = event.timestamp || "";
    time.textContent = event.timestamp_display || this.formatTimestamp(event.timestamp);

    header.append(title, time);
    item.appendChild(header);

    if (event.is_traceback || stage === "traceback") {
      const details = document.createElement("details");
      details.className = "timeline-details";
      details.open = false;

      const summary = document.createElement("summary");
      summary.textContent = "Show traceback";

      const pre = document.createElement("pre");
      pre.textContent = event.message || "";

      details.append(summary, pre);
      item.appendChild(details);
    } else {
      const message = document.createElement("p");
      message.textContent = event.message || "";
      item.appendChild(message);
    }

    return item;
  }

  startLiveTimer() {
    this.stopLiveTimer();
    this.updateLiveTimer();
    this.timerId = window.setInterval(() => this.updateLiveTimer(), 1000);
  }

  stopLiveTimer() {
    if (this.timerId) {
      window.clearInterval(this.timerId);
      this.timerId = null;
    }
  }

  updateLiveTimer() {
    const now = Date.now();
    const startedAt = this.jobCreatedAt || this.firstEventTime() || now;
    const elapsedMs = Math.max(0, now - startedAt);

    this.setText(this.elapsedValue, this.formatDuration(elapsedMs / 1000));
    this.setText(this.etaValue, this.etaText(now));
  }

  etaText(now = Date.now()) {
    const status = this.status;

    if (EventTimeline.COMPLETED_JOB_STATUSES.has(status)) {
      return "Done";
    }

    if (EventTimeline.CANCELLED_JOB_STATUSES.has(status) || EventTimeline.FAILED_JOB_STATUSES.has(status)) {
      return "Stopped";
    }

    const progress = this.currentProgress || this.extractProgress(this.events);
    if (!progress || !progress.total || progress.current <= 0 || progress.current >= progress.total) {
      return "Calculating...";
    }

    const firstProgressAt = this.firstProgressTime();
    if (!firstProgressAt) {
      return "Calculating...";
    }

    // ETA calculation:
    // 1. Find the first persisted `Progress: x/y` event.
    // 2. Use elapsed time since that event as the sample window.
    // 3. Divide by completed/current chunks to get average seconds per chunk.
    // 4. Multiply by remaining chunks. This keeps the estimate responsive while
    //    avoiding backend coupling or external timing libraries.
    const sampleMs = Math.max(1000, now - firstProgressAt);
    const averageMsPerChunk = sampleMs / progress.current;
    const remainingChunks = Math.max(0, progress.total - progress.current);
    const etaSeconds = (averageMsPerChunk * remainingChunks) / 1000;

    if (!Number.isFinite(etaSeconds) || etaSeconds < 0) {
      return "Calculating...";
    }

    return this.formatDuration(etaSeconds);
  }

  extractProgress(events) {
    for (let index = events.length - 1; index >= 0; index -= 1) {
      const parsed = this.parseProgressFromMessage(events[index]?.message || "");
      if (parsed) {
        return parsed;
      }
    }

    return null;
  }

  parseProgressFromMessage(message) {
    const match = String(message || "").match(/Progress:\s*(\d+)\s*\/\s*(\d+)/i);

    if (!match) {
      return null;
    }

    const current = Number.parseInt(match[1], 10);
    const total = Number.parseInt(match[2], 10);

    if (!Number.isFinite(current) || !Number.isFinite(total) || total <= 0) {
      return null;
    }

    return {
      current: Math.max(0, Math.min(current, total)),
      total,
    };
  }

  parseChunkDone(message) {
    const match = String(message || "").match(/Chunk done:\s*(\d+)\s*\/\s*(\d+)(?:;\s*segments=(\d+))?/i);

    if (!match) {
      return null;
    }

    return {
      current: Number.parseInt(match[1], 10),
      total: Number.parseInt(match[2], 10),
      segments: match[3] ? Number.parseInt(match[3], 10) : null,
    };
  }

  firstProgressTime() {
    const firstProgress = this.events.find((event) => this.parseProgressFromMessage(event.message || ""));
    return firstProgress ? this.parseDate(firstProgress.timestamp || "") : null;
  }

  firstEventTime() {
    const first = this.events.find((event) => event.timestamp);
    return first ? this.parseDate(first.timestamp) : null;
  }

  parseDate(value) {
    const ms = Date.parse(String(value || ""));
    return Number.isFinite(ms) ? ms : null;
  }

  stageOf(event) {
    return String(event?.stage || "event").trim().toLowerCase();
  }

  resolveState(stage) {
    if (["failed", "traceback", "error", "cancelled"].includes(stage)) {
      return "danger";
    }

    if (["completed", "done"].includes(stage)) {
      return "success";
    }

    return "active";
  }

  humanizeStage(stage) {
    return String(stage || "event")
      .replace(/[_-]+/g, " ")
      .replace(/\b\w/g, (letter) => letter.toUpperCase());
  }

  shortTime(timestamp) {
    if (!timestamp) {
      return "—";
    }

    const date = new Date(timestamp);
    if (Number.isNaN(date.getTime())) {
      return this.formatTimestamp(timestamp);
    }

    return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }

  formatTimestamp(timestamp) {
    if (!timestamp) {
      return "—";
    }

    return String(timestamp).replace("T", " ").replace("+00:00", " UTC");
  }

  formatDuration(seconds) {
    const safeSeconds = Math.max(0, Math.round(Number(seconds) || 0));
    const hours = Math.floor(safeSeconds / 3600);
    const minutes = Math.floor((safeSeconds % 3600) / 60);
    const rest = safeSeconds % 60;

    if (hours > 0) {
      return `${hours}:${String(minutes).padStart(2, "0")}:${String(rest).padStart(2, "0")}`;
    }

    return `${String(minutes).padStart(2, "0")}:${String(rest).padStart(2, "0")}`;
  }

  setText(element, value) {
    if (element) {
      element.textContent = value;
    }
  }

  escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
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
  static ACTIVE_STATUSES = new Set(["queued", "running", "cancelling", "processing"]);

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
    this.workerHintTitle = document.getElementById("workerHintTitle");
    this.workerHintMessage = document.getElementById("workerHintMessage");
    this.progressCard = document.getElementById("progressCard");
    this.downloads = document.getElementById("doneDownloads");

    this.timer = null;
    this.finalized = false;
    this.lastStatus = this.normalizeStatus(this.statusEl?.textContent || "unknown");
    this.timeline = this.panel ? new EventTimeline(this.panel.dataset.jobId) : null;
    this.actions = this.panel ? new JobActions(this) : null;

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
    const isCancelled = status === "cancelled";
    const isFailed = status === "failed";

    this.setSpinner(status);
    this.updateWorkerHint(status, job);
    this.updateDoneActions(status, job);

    this.progressCard?.classList.toggle("is-processing", isActive);
    this.progressCard?.classList.toggle("is-completed", isCompleted);
    this.progressCard?.classList.toggle("is-failed", isFailed);
    this.progressCard?.classList.toggle("is-cancelled", isCancelled);
    this.panel?.classList.toggle("is-processing", isActive);
    this.panel?.classList.toggle("is-completed", isCompleted);
    this.panel?.classList.toggle("is-failed", isFailed);
    this.panel?.classList.toggle("is-cancelled", isCancelled);
    this.actions?.update(status);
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
    const isCancelled = status === "cancelled";
    const isFailed = status === "failed";

    this.spinner.classList.toggle("stopped", isFinal);
    this.spinner.classList.toggle("is-success", isCompleted);
    this.spinner.classList.toggle("is-error", isFailed);
    this.spinner.classList.toggle("is-cancelled", isCancelled);
    this.spinner.setAttribute("aria-label", isCompleted ? "Completed" : isFailed ? "Failed" : isCancelled ? "Cancelled" : "Processing");
  }

  updateWorkerHint(status, job) {
    if (!this.workerHint) {
      return;
    }

    const shouldShow = status === "queued";

    if (shouldShow) {
      const runtime = job?.worker_runtime;
      const hint = job?.worker_hint;

      if (runtime && typeof runtime === "object") {
        this.workerHint.dataset.workerMode = runtime.mode || "external";
        this.workerHint.dataset.workerState = runtime.state || "stopped";
      }
      if (hint && typeof hint === "object") {
        this.setText(this.workerHintTitle, hint.title || "Queued.");
        this.setText(this.workerHintMessage, hint.message || "Waiting for an available worker.");
      }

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
      return;
    }

    if (status === "cancelled") {
      window.Numen?.toast?.info("The job was cancelled.", "Cancelled");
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


class JobActions {
  constructor(poller) {
    this.poller = poller;
    this.panel = poller?.panel || document.getElementById("jobPanel");
    this.cancelButton = document.getElementById("cancelJobButton");
    this.retryButton = document.getElementById("retryJobButton");

    this.bindEvents();
    this.update(poller?.lastStatus || this.panel?.dataset.jobStatus || "unknown");
  }

  bindEvents() {
    this.cancelButton?.addEventListener("click", () => this.confirmCancel());
    this.retryButton?.addEventListener("click", () => this.retryJob());
  }

  update(status) {
    const normalized = String(status || "unknown").trim().toLowerCase();
    const canCancel = normalized === "queued" || normalized === "running" || normalized === "processing";
    const canRetry = normalized === "failed" || normalized === "cancelled";

    this.setVisible(this.cancelButton, canCancel);
    this.setVisible(this.retryButton, canRetry);
  }

  setVisible(button, shouldShow) {
    if (!button) {
      return;
    }

    button.classList.toggle("hidden", !shouldShow);
    button.setAttribute("aria-hidden", shouldShow ? "false" : "true");
    button.disabled = !shouldShow || button.getAttribute("aria-busy") === "true";
  }

  confirmCancel() {
    if (!this.cancelButton || this.cancelButton.disabled) {
      return;
    }

    const runCancel = async () => {
      await this.cancelJob();
      return true;
    };

    if (window.Numen?.modal?.confirm) {
      window.Numen.modal.confirm({
        title: "Cancel transcription?",
        description: "Are you sure? This will stop the queued job now. If the worker already started, Numen Script will preserve the cancelled state at the next safe checkpoint.",
        confirmLabel: "Cancel job",
        danger: true,
        onConfirm: runCancel,
      });
      return;
    }

    if (window.confirm("Cancel transcription?")) {
      runCancel().catch((error) => window.Numen?.toast?.error(error.message || "Job could not be cancelled."));
    }
  }

  async cancelJob() {
    const url = this.cancelButton?.dataset.cancelUrl;

    if (!url) {
      throw new Error("Cancel endpoint is not configured.");
    }

    this.setBusy(this.cancelButton, true);

    try {
      const payload = await this.postJson(url);
      const job = payload.job || { status: payload.status };
      const status = String(job.status || payload.status || "cancelled").toLowerCase();

      if (this.panel) {
        this.panel.dataset.jobStatus = status;
      }

      if (this.poller && payload.job) {
        this.poller.updateJobView(payload.job);
        this.poller.lastStatus = status;
        await this.poller.refreshTimeline().catch(() => null);

        if (JobPoller.FINAL_STATUSES.has(status)) {
          await this.poller.handleFinalState(status, payload.job).catch(() => null);
        } else {
          this.poller.finalized = false;
          this.poller.schedule(400);
        }
      } else {
        this.update(status);
      }

      if (status === "cancelling") {
        window.Numen?.toast?.info("Cancellation requested. Waiting for the worker to stop safely.", "Cancelling");
      } else {
        window.Numen?.toast?.info("Job cancelled.", "Cancelled");
      }
    } catch (error) {
      window.Numen?.toast?.error(error.message || "Job could not be cancelled.", "Cancel failed");
      throw error;
    } finally {
      this.setBusy(this.cancelButton, false);
      this.update(this.panel?.dataset.jobStatus || this.poller?.lastStatus || "unknown");
    }
  }

  async retryJob() {
    const url = this.retryButton?.dataset.retryUrl;

    if (!url || !this.retryButton || this.retryButton.disabled) {
      return;
    }

    this.setBusy(this.retryButton, true);

    try {
      const payload = await this.postJson(url);

      if (!payload.job_url) {
        throw new Error("Retry endpoint did not return a job URL.");
      }

      window.Numen?.toast?.success("A new processing attempt was queued.", "Retry queued");
      window.setTimeout(() => {
        window.location.assign(payload.job_url);
      }, 180);
    } catch (error) {
      this.setBusy(this.retryButton, false);
      window.Numen?.toast?.error(error.message || "Job could not be retried.", "Retry failed");
    }
  }

  async postJson(url) {
    const response = await fetch(url, {
      method: "POST",
      headers: { Accept: "application/json" },
      cache: "no-store",
    });

    const contentType = response.headers.get("content-type") || "";
    const payload = contentType.includes("application/json") ? await response.json() : {};

    if (!response.ok) {
      throw new Error(payload.error || `HTTP ${response.status}`);
    }

    return payload;
  }

  setBusy(button, isBusy) {
    if (!button) {
      return;
    }

    button.disabled = isBusy;

    if (isBusy) {
      button.setAttribute("aria-busy", "true");
      button.dataset.originalText = button.dataset.originalText || button.textContent || "";
      button.textContent = "Working...";
      return;
    }

    button.removeAttribute("aria-busy");
    if (button.dataset.originalText) {
      button.textContent = button.dataset.originalText;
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
