"use strict";

/**
 * Numen Script Transcript Editor
 *
 * The editor is intentionally split into small classes:
 * - AudioPlayer manages playback and media fallback.
 * - WaveformRenderer draws a local Web Audio waveform and keeps the playhead in sync.
 * - SpeakerManager handles inline speaker renaming.
 * - SpeakerFilter and ReviewFilter apply progressive-disclosure filters without page reloads.
 * - IssueNavigator jumps through review-priority segments.
 * - TranscriptEditor orchestrates editing, history, search, export, and synchronization.
 */

class TimeFormatter {
  static format(seconds) {
    if (!Number.isFinite(seconds) || seconds < 0) {
      return "00:00";
    }

    const totalSeconds = Math.floor(seconds);
    const hours = Math.floor(totalSeconds / 3600);
    const minutes = Math.floor((totalSeconds % 3600) / 60);
    const secs = totalSeconds % 60;

    if (hours > 0) {
      return `${String(hours).padStart(2, "0")}:${String(minutes).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
    }

    return `${String(minutes).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }
}

class TextUtils {
  static escapeHtml(value) {
    return String(value || "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#039;");
  }

  static normalizeSpace(value) {
    return String(value || "").replace(/\s+/g, " ").trim();
  }

  static escapeRegExp(value) {
    return String(value || "").replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }
}

class EditorAnalysisData {
  static read() {
    const node = document.getElementById("editorAnalysisData");

    if (!node) {
      return {};
    }

    try {
      return JSON.parse(node.textContent || "{}");
    } catch (_error) {
      return {};
    }
  }
}

class CaretManager {
  static getOffset(root) {
    const selection = window.getSelection();

    if (!selection || selection.rangeCount === 0) {
      return 0;
    }

    const range = selection.getRangeAt(0);

    if (!root.contains(range.startContainer)) {
      return 0;
    }

    const prefixRange = document.createRange();

    prefixRange.selectNodeContents(root);
    prefixRange.setEnd(range.startContainer, range.startOffset);

    return prefixRange.toString().length;
  }

  static setOffset(root, offset) {
    if (!root) {
      return;
    }

    const safeOffset = Math.max(0, offset);
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    const range = document.createRange();
    const selection = window.getSelection();

    let current = 0;
    let node = walker.nextNode();

    while (node) {
      const next = current + node.nodeValue.length;

      if (safeOffset <= next) {
        range.setStart(node, safeOffset - current);
        range.collapse(true);

        selection.removeAllRanges();
        selection.addRange(range);
        return;
      }

      current = next;
      node = walker.nextNode();
    }

    range.selectNodeContents(root);
    range.collapse(false);

    selection.removeAllRanges();
    selection.addRange(range);
  }

  static isAtStart(root) {
    return this.getOffset(root) === 0;
  }
}

class HistoryManager {
  constructor({ maxSize = 90 } = {}) {
    this.maxSize = maxSize;
    this.undoStack = [];
    this.redoStack = [];
    this.isRestoring = false;
  }

  capture(snapshot) {
    if (this.isRestoring || !snapshot) {
      return;
    }

    const last = this.undoStack[this.undoStack.length - 1];
    const currentSerialized = JSON.stringify(snapshot);

    if (last && JSON.stringify(last) === currentSerialized) {
      return;
    }

    this.undoStack.push(snapshot);

    if (this.undoStack.length > this.maxSize) {
      this.undoStack.shift();
    }

    this.redoStack = [];
  }

  undo(currentSnapshot) {
    if (this.undoStack.length <= 1) {
      return null;
    }

    const current = this.undoStack.pop();
    this.redoStack.push(currentSnapshot || current);

    return this.undoStack[this.undoStack.length - 1];
  }

  redo() {
    if (this.redoStack.length === 0) {
      return null;
    }

    const next = this.redoStack.pop();
    this.undoStack.push(next);

    return next;
  }

  restore(callback) {
    this.isRestoring = true;

    try {
      callback();
    } finally {
      this.isRestoring = false;
    }
  }

  reset(snapshot) {
    this.undoStack = snapshot ? [snapshot] : [];
    this.redoStack = [];
  }
}

class TranscriptOutbox {
  constructor(jobId, clientId) {
    this.jobId = jobId;
    this.clientId = clientId;
    this.outboxId = `${jobId}:${clientId}`;
    this.databaseName = "numen-transcript-workspace-v1";
    this.storeName = "outbox_v2";
    this.fallbackKey = `numen:transcript-outbox:${this.outboxId}`;
    this.databasePromise = null;
  }

  async read() {
    const fallback = this.readFallback();

    try {
      const database = await this.open();
      const value = await this.request(database, "readonly", (store) => store.get(this.outboxId));

      return this.newerEnvelope(value, fallback);
    } catch (_error) {
      return fallback;
    }
  }

  async write(envelope) {
    const value = this.storageValue(envelope);

    try {
      const database = await this.open();
      await this.request(database, "readwrite", (store) => store.put(value));
      const fallback = this.readFallback();
      if (!fallback || this.newerEnvelope(value, fallback) === value) {
        this.clearFallback();
      }
      return;
    } catch (_error) {
      this.writeFallback(value);
    }
  }

  writeEmergency(envelope) {
    this.writeFallback(this.storageValue(envelope));
  }

  storageValue(envelope) {
    return this.clone({
      ...envelope,
      outboxId: this.outboxId,
      jobId: this.jobId,
      clientId: this.clientId,
      storedAt: new Date().toISOString(),
    });
  }

  async clear() {
    try {
      const database = await this.open();
      await this.request(database, "readwrite", (store) => store.delete(this.outboxId));
    } catch (_error) {
      // The synchronous fallback is still cleared below.
    }

    this.clearFallback();
  }

  open() {
    if (this.databasePromise) {
      return this.databasePromise;
    }

    this.databasePromise = new Promise((resolve, reject) => {
      if (!window.indexedDB) {
        reject(new Error("IndexedDB is unavailable."));
        return;
      }

      const request = window.indexedDB.open(this.databaseName, 2);

      request.onupgradeneeded = () => {
        const database = request.result;

        if (!database.objectStoreNames.contains(this.storeName)) {
          database.createObjectStore(this.storeName, { keyPath: "outboxId" });
        }
      };
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error || new Error("IndexedDB could not be opened."));
      request.onblocked = () => reject(new Error("IndexedDB upgrade is blocked."));
    });

    return this.databasePromise;
  }

  request(database, mode, operation) {
    return new Promise((resolve, reject) => {
      const transaction = database.transaction(this.storeName, mode);
      const store = transaction.objectStore(this.storeName);
      const request = operation(store);
      let result;

      request.onsuccess = () => {
        result = request.result;
      };
      request.onerror = () => reject(request.error || new Error("IndexedDB request failed."));
      transaction.onabort = () => reject(transaction.error || new Error("IndexedDB transaction aborted."));
      transaction.onerror = () => reject(transaction.error || new Error("IndexedDB transaction failed."));
      transaction.oncomplete = () => resolve(result);
    });
  }

  readFallback() {
    try {
      const raw = window.localStorage.getItem(this.fallbackKey);
      return raw ? JSON.parse(raw) : null;
    } catch (_error) {
      return null;
    }
  }

  writeFallback(value) {
    try {
      window.localStorage.setItem(this.fallbackKey, JSON.stringify(value));
    } catch (error) {
      throw new Error("Local recovery storage is unavailable.", { cause: error });
    }
  }

  clearFallback() {
    try {
      window.localStorage.removeItem(this.fallbackKey);
    } catch (_error) {
      // Nothing else can be done when browser storage is disabled.
    }
  }

  newerEnvelope(first, second) {
    if (!first) {
      return second;
    }
    if (!second) {
      return first;
    }
    const timestamp = (value) => {
      const operationTimestamp = Math.max(
      Date.parse(value?.draft?.updatedAt || "") || 0,
      Date.parse(value?.inFlight?.createdAt || "") || 0
      );
      return operationTimestamp || Date.parse(value?.storedAt || "") || 0;
    };
    return timestamp(second) > timestamp(first) ? second : first;
  }

  clone(value) {
    if (typeof structuredClone === "function") {
      return structuredClone(value);
    }

    return JSON.parse(JSON.stringify(value));
  }
}

class TranscriptWorkspaceSync {
  constructor(editor, config = {}) {
    this.editor = editor;
    this.config = config || {};
    this.jobId = String(this.config.job_id || "");
    this.documentUrl = String(this.config.document_url || "");
    this.revisionsUrl = String(this.config.revisions_url || "");
    this.exportUrl = String(this.config.export_url || "");
    this.revision = Number(this.config.revision || 1);
    this.sha256 = String(this.config.sha256 || "");
    this.clientId = this.resolveClientId();

    this.statusElement = document.getElementById("editorSaveStatus");
    this.saveButton = document.getElementById("saveTranscriptNow");
    this.historyButton = document.getElementById("transcriptVersionHistory");

    this.outbox = new TranscriptOutbox(this.jobId, this.clientId);
    this.envelope = { jobId: this.jobId, inFlight: null, draft: null };
    this.pendingPersistence = null;
    this.activePersistence = null;
    this.saveTimer = null;
    this.draftTimer = null;
    this.activeSave = null;
    this.dirty = false;
    this.draftDirty = false;
    this.blocked = false;
    this.currentConflict = null;
    this.currentConflictOperation = null;
    this.earlySegments = null;
    this.ready = false;

    this.bindEvents();
  }

  async initialize() {
    if (!this.jobId || !this.documentUrl) {
      this.setStatus("error", "Server workspace is unavailable");
      return;
    }

    const serverSegments = this.editor.toApiSegments();

    try {
      const stored = await this.outbox.read();

      if (stored && stored.jobId === this.jobId) {
        this.envelope = {
          jobId: this.jobId,
          inFlight: stored.inFlight || null,
          draft: stored.draft || null,
        };
      }
    } catch (_error) {
      this.setStatus("error", "Local recovery storage is unavailable");
    }

    this.ready = true;

    if (this.earlySegments) {
      this.envelope.draft = {
        segments: this.earlySegments,
        baseRevision: this.revision,
        baseSha256: this.sha256,
        basedOnMutationId: this.envelope.inFlight?.mutationId || null,
        updatedAt: new Date().toISOString(),
      };
      this.dirty = true;
      this.draftDirty = false;
      try {
        await this.persistEnvelope();
      } catch (_error) {
        this.setStatus("error", "Local recovery storage is unavailable");
      }
      this.earlySegments = null;
    }

    if (this.envelope.inFlight) {
      this.dirty = true;
      const recoveredSegments =
        this.envelope.draft?.segments ||
        (this.envelope.inFlight.kind !== "restore" ? this.envelope.inFlight.segments : null);
      if (recoveredSegments) {
        this.editor.replaceFromWorkspace(recoveredSegments, { resetHistory: true });
      }
      this.setStatus("saving", "Recovering an interrupted save…");
      await this.sendPendingMutation(this.envelope.inFlight, { replaying: true });
      if (this.blocked || this.envelope.inFlight) {
        return;
      }
    }

    if (this.envelope.draft) {
      const draft = this.envelope.draft;
      const basedOnCurrent =
        Number(draft.baseRevision) === this.revision &&
        String(draft.baseSha256) === this.sha256;

      this.editor.replaceFromWorkspace(draft.segments, { resetHistory: true });
      this.dirty = true;
      this.draftDirty = true;

      if (!basedOnCurrent) {
        this.handleConflict(
          {
            revision: this.revision,
            sha256: this.sha256,
            segments: serverSegments,
          },
          "A newer server revision exists than the recovered local draft."
        );
        return;
      }

      this.setStatus("dirty", "Recovered local changes · waiting to save");
      this.scheduleSave(250);
      return;
    }

    this.setStatus("saved", `Saved · revision ${this.revision}`);
  }

  bindEvents() {
    this.saveButton?.addEventListener("click", () => {
      void this.flushNow();
    });

    this.historyButton?.addEventListener("click", () => {
      void this.openHistory();
    });

    window.addEventListener("online", () => {
      if (this.dirty && !this.blocked) {
        this.setStatus("dirty", "Connection restored · waiting to save");
        this.scheduleSave(100);
      }
    });

    window.addEventListener("pagehide", () => {
      if (this.draftDirty) {
        this.captureDraft();
      }
      if (this.dirty) {
        try {
          this.outbox.writeEmergency(this.envelope);
        } catch (_error) {
          // The beforeunload guard still warns for an unresolved offline/error state.
        }
      }
    });

    window.addEventListener("beforeunload", (event) => {
      const state = this.statusElement?.dataset.state || "";

      if (this.dirty && ["conflict", "error", "offline"].includes(state)) {
        event.preventDefault();
        event.returnValue = "";
      }
    });
  }

  markChanged({ persistImmediately = false } = {}) {
    if (!this.ready) {
      this.earlySegments = this.editor.toApiSegments();
      return;
    }

    this.dirty = true;
    this.draftDirty = true;

    window.clearTimeout(this.draftTimer);
    if (persistImmediately) {
      this.captureDraft();
    } else {
      this.draftTimer = window.setTimeout(() => this.captureDraft(), 180);
    }

    if (!this.blocked) {
      this.setStatus("dirty", "Unsaved changes");
      this.scheduleSave(1400);
    }
  }

  captureDraft() {
    window.clearTimeout(this.draftTimer);
    const inFlight = this.envelope.inFlight;

    this.envelope.draft = {
      segments: this.editor.toApiSegments(),
      baseRevision: this.revision,
      baseSha256: this.sha256,
      basedOnMutationId: inFlight?.mutationId || null,
      updatedAt: new Date().toISOString(),
    };
    this.draftDirty = false;
    void this.persistEnvelope().catch(() => {
      this.setStatus("error", "Local recovery storage is unavailable");
    });
  }

  scheduleSave(delay) {
    window.clearTimeout(this.saveTimer);
    this.saveTimer = window.setTimeout(() => {
      void this.flush();
    }, delay);
  }

  async flushNow() {
    window.clearTimeout(this.saveTimer);

    if (this.blocked) {
      this.showConflictDialog();
      return false;
    }

    if (this.activeSave) {
      await this.activeSave;
    }

    if (this.dirty && !this.blocked) {
      await this.flush();
    }

    return !this.dirty && !this.blocked;
  }

  async flush() {
    if (this.blocked) {
      return;
    }

    if (this.activeSave) {
      return this.activeSave;
    }

    if (this.envelope.inFlight) {
      this.setStatus("saving", "Retrying saved changes…");
      this.activeSave = this.sendPendingMutation(this.envelope.inFlight, { replaying: true }).finally(
        () => {
          this.activeSave = null;
        }
      );
      return this.activeSave;
    }

    if (!this.dirty) {
      return;
    }

    if (this.draftDirty || !this.envelope.draft) {
      this.captureDraft();
    }

    try {
      await this.persistEnvelope();
    } catch (_error) {
      this.setStatus("error", "Save paused · local recovery storage failed");
      return;
    }

    const draft = this.envelope.draft;

    if (!draft) {
      return;
    }

    if (
      Number(draft.baseRevision) !== this.revision ||
      String(draft.baseSha256) !== this.sha256
    ) {
      let current;
      try {
        current = await this.fetchCurrentDocument();
      } catch (_error) {
        this.setStatus("offline", "Offline · changes kept locally");
        return;
      }
      this.handleConflict(current, "The local draft was based on an older revision.");
      return;
    }

    const mutation = {
      kind: "save",
      jobId: this.jobId,
      baseRevision: this.revision,
      baseSha256: this.sha256,
      mutationId: this.newMutationId(),
      segments: draft.segments,
      createdAt: new Date().toISOString(),
    };

    this.envelope.inFlight = mutation;
    this.envelope.draft = null;
    try {
      await this.persistEnvelope();
    } catch (_error) {
      this.envelope.inFlight = null;
      this.envelope.draft = draft;
      this.setStatus("error", "Save paused · local recovery storage failed");
      return;
    }
    this.setStatus("saving", "Saving…");
    this.activeSave = this.sendPendingMutation(mutation).finally(() => {
      this.activeSave = null;
    });
    return this.activeSave;
  }

  sendPendingMutation(mutation, options = {}) {
    if (mutation?.kind === "restore") {
      return this.sendRestoreMutation(mutation, options);
    }
    return this.sendMutation(mutation, options);
  }

  async sendMutation(mutation, { replaying = false } = {}) {
    let response;

    try {
      response = await fetch(this.documentUrl, {
        method: "PUT",
        headers: {
          "Content-Type": "application/json",
          "Accept": "application/json",
        },
        body: JSON.stringify({
          job_id: this.jobId,
          base_revision: mutation.baseRevision,
          base_sha256: mutation.baseSha256,
          mutation_id: mutation.mutationId,
          segments: mutation.segments,
        }),
      });
    } catch (_error) {
      this.dirty = true;
      this.setStatus("offline", "Offline · changes kept locally");
      return;
    }

    let data = null;
    try {
      data = await response.json();
    } catch (_error) {
      // A generic failure is handled below without trusting an invalid body.
    }

    if (response.status === 409 && data?.current) {
      this.dirty = true;
      this.handleConflict(data.current, data.error?.message || "A newer revision exists.");
      return;
    }

    if (!response.ok || !data?.document) {
      this.dirty = true;
      if (response.status === 422) {
        this.envelope.inFlight = null;
        if (!this.envelope.draft) {
          this.envelope.draft = {
            segments: mutation.segments,
            baseRevision: this.revision,
            baseSha256: this.sha256,
            basedOnMutationId: null,
            updatedAt: new Date().toISOString(),
          };
        }
        try {
          await this.persistEnvelope();
        } catch (_error) {
          // The status below already warns that the edit still needs attention.
        }
      }
      this.setStatus("error", "Save failed · changes kept locally");
      window.Numen?.toast?.error(data?.error?.message || "Transcript could not be saved.");
      return;
    }

    const document = data.document;
    const advancedAfterReplay =
      replaying &&
      Boolean(data.idempotent_replay) &&
      Number(document.revision) > Number(data.applied_revision);

    this.revision = Number(document.revision);
    this.sha256 = String(document.sha256);
    this.envelope.inFlight = null;

    if (advancedAfterReplay) {
      if (!this.envelope.draft) {
        this.envelope.draft = {
          segments: mutation.segments,
          baseRevision: Number(document.revision),
          baseSha256: String(document.sha256),
          basedOnMutationId: null,
          updatedAt: new Date().toISOString(),
        };
      }
      try {
        await this.persistEnvelope();
      } catch (_error) {
        this.setStatus("error", "Local recovery storage is unavailable");
      }
      this.dirty = true;
      this.handleConflict(
        document,
        "The recovered save succeeded earlier, but another editor has since made changes."
      );
      return;
    }

    if (this.envelope.draft) {
      this.envelope.draft.baseRevision = this.revision;
      this.envelope.draft.baseSha256 = this.sha256;
      this.envelope.draft.basedOnMutationId = null;
      this.dirty = true;
      this.draftDirty = false;
      try {
        await this.persistEnvelope();
      } catch (_error) {
        this.setStatus("error", "Local recovery storage is unavailable");
        return;
      }
      this.setStatus("dirty", "New changes · waiting to save");
      this.scheduleSave(100);
      return;
    }

    if (replaying && !this.segmentsMatch(mutation.segments)) {
      this.editor.replaceFromWorkspace(document.segments || [], { resetHistory: true });
    }

    this.dirty = false;
    this.draftDirty = false;
    await this.clearEnvelope();
    this.setStatus("saved", `Saved · revision ${this.revision}`);
  }

  async sendRestoreMutation(mutation, { replaying = false } = {}) {
    let response;

    try {
      response = await fetch(`${this.revisionsUrl}/${mutation.targetRevision}/restore`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Accept": "application/json",
        },
        body: JSON.stringify({
          job_id: this.jobId,
          base_revision: mutation.baseRevision,
          base_sha256: mutation.baseSha256,
          mutation_id: mutation.mutationId,
        }),
      });
    } catch (_error) {
      this.dirty = true;
      this.setStatus("offline", "Offline · restore request kept locally");
      return;
    }

    let data = null;
    try {
      data = await response.json();
    } catch (_error) {
      // The response contract is checked below.
    }

    if (response.status === 409 && data?.current) {
      this.dirty = true;
      this.handleConflict(
        data.current,
        data.error?.message || "A newer revision exists.",
        mutation
      );
      return;
    }

    if (!response.ok || !data?.document) {
      if ([400, 404, 422].includes(response.status)) {
        this.envelope.inFlight = null;
        this.dirty = false;
        this.draftDirty = false;
        await this.clearEnvelope();
        this.setStatus("saved", `Saved · revision ${this.revision}`);
      } else {
        this.dirty = true;
        this.setStatus("error", "Restore failed · request kept locally");
      }
      window.Numen?.toast?.error(data?.error?.message || "Revision could not be restored.");
      return;
    }

    const document = data.document;
    const advancedAfterReplay =
      replaying &&
      Boolean(data.idempotent_replay) &&
      Number(document.revision) > Number(data.applied_revision);

    this.revision = Number(document.revision);
    this.sha256 = String(document.sha256);
    this.envelope.inFlight = null;

    if (this.envelope.draft) {
      try {
        await this.persistEnvelope();
      } catch (_error) {
        this.setStatus("error", "Local recovery storage is unavailable");
      }
      this.handleConflict(
        document,
        "The revision was restored, but this tab also contains newer local edits."
      );
      return;
    }

    this.applyDocument(document);
    this.dirty = false;
    this.draftDirty = false;
    await this.clearEnvelope();
    this.setStatus("saved", `Restored · revision ${this.revision}`);

    if (advancedAfterReplay) {
      window.Numen?.toast?.warning(
        "The restore had already succeeded; a newer server revision is now displayed."
      );
    } else {
      window.Numen?.toast?.success(
        `Revision ${mutation.targetRevision} restored as revision ${data.applied_revision}.`
      );
    }
  }

  async fetchCurrentDocument() {
    const response = await fetch(this.documentUrl, {
      headers: { "Accept": "application/json" },
      cache: "no-store",
    });

    if (!response.ok) {
      throw new Error("Current transcript revision could not be loaded.");
    }

    return response.json();
  }

  handleConflict(current, message, operation = null) {
    this.blocked = true;
    this.currentConflict = current;
    this.currentConflictOperation = operation || this.envelope.inFlight;
    this.dirty = true;
    this.setStatus("conflict", "Save paused · revision conflict");
    window.Numen?.toast?.warning(message, "Newer transcript version found");
    window.setTimeout(() => this.showConflictDialog(), 0);
  }

  showConflictDialog() {
    if (!this.currentConflict || !window.Numen?.modal) {
      return;
    }

    const content = document.createElement("div");
    const message = document.createElement("p");
    const actions = document.createElement("div");
    const useServer = document.createElement("button");

    const restoreOperation = this.currentConflictOperation?.kind === "restore";

    message.textContent = restoreOperation
      ? `Revision ${this.currentConflictOperation.targetRevision} was not restored because a newer server revision exists.`
      : "Your local draft is safe. Choose explicitly whether to replace the newer server version or load it.";
    actions.className = "transcript-conflict-actions";
    useServer.type = "button";
    useServer.className = "button";
    useServer.textContent = "Use server version";
    actions.appendChild(useServer);
    content.append(message, actions);

    const overlay = window.Numen.modal.open({
      title: "Resolve transcript conflict",
      description: "Another tab or a recovered session saved a newer revision.",
      content,
      confirmLabel: restoreOperation
        ? `Restore revision ${this.currentConflictOperation.targetRevision}`
        : "Replace with my local draft",
      cancelLabel: "Decide later",
      danger: true,
      onConfirm: async () => {
        await this.keepLocalAfterConflict();
      },
    });

    useServer.addEventListener("click", async () => {
      await this.useServerAfterConflict();
      window.Numen.modal.close();
    });

    return overlay;
  }

  async keepLocalAfterConflict() {
    const current = this.currentConflict;
    const operation = this.currentConflictOperation;

    if (!current) {
      return;
    }

    if (operation?.kind === "restore") {
      this.revision = Number(current.revision);
      this.sha256 = String(current.sha256);
      this.envelope.inFlight = {
        ...operation,
        baseRevision: this.revision,
        baseSha256: this.sha256,
        mutationId: this.newMutationId(),
        createdAt: new Date().toISOString(),
      };
      this.blocked = false;
      this.currentConflict = null;
      this.currentConflictOperation = null;
      this.dirty = true;
      this.draftDirty = false;
      await this.persistEnvelope();
      await this.flush();
      return;
    }

    const localSegments =
      this.envelope.draft?.segments ||
      this.envelope.inFlight?.segments ||
      this.editor.toApiSegments();

    this.revision = Number(current.revision);
    this.sha256 = String(current.sha256);
    this.envelope.inFlight = null;
    this.envelope.draft = {
      segments: localSegments,
      baseRevision: this.revision,
      baseSha256: this.sha256,
      basedOnMutationId: null,
      updatedAt: new Date().toISOString(),
    };
    this.blocked = false;
    this.currentConflict = null;
    this.currentConflictOperation = null;
    this.dirty = true;
    this.draftDirty = false;
    await this.persistEnvelope();
    await this.flush();
  }

  async useServerAfterConflict() {
    if (!this.currentConflict) {
      return;
    }

    this.applyDocument(this.currentConflict);
    this.blocked = false;
    this.currentConflict = null;
    this.currentConflictOperation = null;
    this.dirty = false;
    this.draftDirty = false;
    this.envelope = { jobId: this.jobId, inFlight: null, draft: null };
    await this.clearEnvelope();
    this.setStatus("saved", `Saved · revision ${this.revision}`);
  }

  applyDocument(document) {
    this.revision = Number(document.revision);
    this.sha256 = String(document.sha256);
    this.editor.replaceFromWorkspace(document.segments || [], { resetHistory: true });
  }

  async openHistory() {
    const clean = await this.flushNow();

    if (!clean) {
      window.Numen?.toast?.warning("Resolve or save the local draft before restoring history.");
      return;
    }

    let response;
    try {
      response = await fetch(this.revisionsUrl, {
        headers: { "Accept": "application/json" },
        cache: "no-store",
      });
    } catch (_error) {
      window.Numen?.toast?.error("Version history is unavailable while offline.");
      return;
    }

    if (!response.ok) {
      window.Numen?.toast?.error("Version history could not be loaded.");
      return;
    }

    const data = await response.json();
    const list = document.createElement("div");
    list.className = "transcript-version-list";

    (data.revisions || []).forEach((revision) => {
      const row = document.createElement("article");
      const details = document.createElement("div");
      const title = document.createElement("strong");
      const metadata = document.createElement("small");
      const restore = document.createElement("button");

      row.className = "transcript-version-row";
      title.textContent = `Revision ${revision.revision}`;
      metadata.textContent = `${revision.reason.replaceAll("_", " ")} · ${new Date(revision.created_at).toLocaleString()}`;
      details.append(title, metadata);
      restore.type = "button";
      restore.className = "button button-quiet";
      restore.textContent = Number(revision.revision) === this.revision ? "Current" : "Restore";
      restore.disabled = Number(revision.revision) === this.revision;
      restore.addEventListener("click", () => {
        void this.restoreRevision(Number(revision.revision));
      });
      row.append(details, restore);
      list.appendChild(row);
    });

    window.Numen?.modal?.open({
      title: "Transcript version history",
      description: "Restoring a version creates a new revision and preserves the existing history.",
      content: list,
      confirmLabel: "Close",
      cancelLabel: "Close",
    });
  }

  async restoreRevision(revision) {
    if (!window.confirm(`Restore transcript revision ${revision}?`)) {
      return;
    }

    window.Numen?.modal?.close();
    const clean = await this.flushNow();
    if (!clean) {
      window.Numen?.toast?.warning("Save or resolve local changes before restoring a revision.");
      return;
    }

    const mutation = {
      kind: "restore",
      jobId: this.jobId,
      targetRevision: revision,
      baseRevision: this.revision,
      baseSha256: this.sha256,
      mutationId: this.newMutationId(),
      createdAt: new Date().toISOString(),
    };
    this.envelope.inFlight = mutation;
    this.dirty = true;

    try {
      await this.persistEnvelope();
    } catch (_error) {
      this.envelope.inFlight = null;
      this.dirty = false;
      this.setStatus("error", "Restore paused · local recovery storage failed");
      return;
    }

    this.setStatus("saving", `Restoring revision ${revision}…`);
    this.activeSave = this.sendPendingMutation(mutation).finally(() => {
      this.activeSave = null;
    });
    await this.activeSave;
  }

  async prepareExport(format, includeTimestamps, includeSpeakers) {
    const clean = await this.flushNow();

    if (!clean) {
      throw new Error("Save or resolve the local transcript before exporting.");
    }

    const query = new URLSearchParams({
      include_timestamps: String(Boolean(includeTimestamps)),
      include_speakers: String(Boolean(includeSpeakers)),
      revision: String(this.revision),
      sha256: this.sha256,
    });
    const link = document.createElement("a");

    link.href = `${this.exportUrl}/${encodeURIComponent(format)}?${query}`;
    link.download = "";
    document.body.appendChild(link);
    link.click();
    link.remove();
  }

  persistEnvelope() {
    this.pendingPersistence = JSON.parse(JSON.stringify(this.envelope));

    if (this.activePersistence) {
      return this.activePersistence;
    }

    this.activePersistence = (async () => {
      while (this.pendingPersistence) {
        const snapshot = this.pendingPersistence;
        this.pendingPersistence = null;
        await this.outbox.write(snapshot);
      }
    })().finally(() => {
      this.activePersistence = null;
    });
    return this.activePersistence;
  }

  async clearEnvelope() {
    this.pendingPersistence = null;
    await this.activePersistence?.catch(() => undefined);

    if (this.envelope.inFlight || this.envelope.draft) {
      await this.persistEnvelope();
      return false;
    }

    await this.outbox.clear();
    if (this.envelope.inFlight || this.envelope.draft) {
      await this.persistEnvelope();
      return false;
    }
    return true;
  }

  resolveClientId() {
    const key = "numen:transcript-workspace-client-id";

    try {
      const existing = window.sessionStorage.getItem(key);
      if (existing) {
        return existing;
      }
      const value = window.crypto?.randomUUID?.() ||
        `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
      window.sessionStorage.setItem(key, value);
      return value;
    } catch (_error) {
      return window.crypto?.randomUUID?.() ||
        `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
    }
  }

  segmentsMatch(segments) {
    try {
      return JSON.stringify(this.editor.toApiSegments()) === JSON.stringify(segments || []);
    } catch (_error) {
      return false;
    }
  }

  newMutationId() {
    const value = window.crypto?.randomUUID?.() ||
      `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
    return `mutation:${value}`;
  }

  setStatus(state, message) {
    if (!this.statusElement) {
      return;
    }

    this.statusElement.dataset.state = state;
    this.statusElement.className = `editor-save-status is-${state}`;
    this.statusElement.textContent = message;

    if (this.saveButton) {
      this.saveButton.disabled = state === "saving";
    }
  }
}

class AudioPlayer {
  constructor() {
    this.audio = document.getElementById("transcriptAudio");
    this.playButton = document.getElementById("editorPlayButton");
    this.playIcon = document.getElementById("editorPlayIcon");
    this.skipBackButton = document.getElementById("editorSkipBack");
    this.skipForwardButton = document.getElementById("editorSkipForward");
    this.playbackRateSelect = document.getElementById("editorPlaybackRate");
    this.currentTimeLabel = document.getElementById("editorCurrentTime");
    this.durationLabel = document.getElementById("editorDuration");
    this.progressTrack = document.getElementById("editorProgressTrack");
    this.progressFill = document.getElementById("editorProgressFill");
    this.progressHandle = document.getElementById("editorProgressHandle");
    this.statusLabel = document.getElementById("editorPlayerStatus");

    this.timeUpdateCallbacks = [];
    this.metadataCallbacks = [];
    this.sourceFallbackUsed = false;

    this.bindEvents();
  }

  bindEvents() {
    if (!this.audio) {
      return;
    }

    this.playButton?.addEventListener("click", () => {
      this.toggle();
    });

    this.skipBackButton?.addEventListener("click", () => {
      this.seekRelative(-5);
    });

    this.skipForwardButton?.addEventListener("click", () => {
      this.seekRelative(5);
    });

    this.playbackRateSelect?.addEventListener("change", () => {
      const nextRate = Number(this.playbackRateSelect.value);
      const safeRate = Number.isFinite(nextRate) && nextRate > 0 ? nextRate : 1;

      this.audio.defaultPlaybackRate = safeRate;
      this.audio.playbackRate = safeRate;
    });

    this.audio.addEventListener("loadedmetadata", () => {
      this.updateUi();
      this.emitMetadata();

      if (this.statusLabel) {
        this.statusLabel.textContent = this.sourceFallbackUsed
          ? "Fallback audio loaded. Click any segment or waveform point to navigate."
          : "Audio loaded. Click any segment or waveform point to navigate.";
      }
    });

    this.audio.addEventListener("timeupdate", () => {
      this.updateUi();
      this.emitTimeUpdate();
    });

    this.audio.addEventListener("play", () => {
      this.updatePlayState(true);
    });

    this.audio.addEventListener("pause", () => {
      this.updatePlayState(false);
    });

    this.audio.addEventListener("ended", () => {
      this.updatePlayState(false);
    });

    this.audio.addEventListener("error", () => {
      this.tryFallbackSource();
    });

    this.progressTrack?.addEventListener("click", (event) => {
      this.seekFromPointer(event);
    });

    this.progressTrack?.addEventListener("keydown", (event) => {
      if (event.key === "ArrowLeft") {
        event.preventDefault();
        this.seekRelative(-5);
      }

      if (event.key === "ArrowRight") {
        event.preventDefault();
        this.seekRelative(5);
      }
    });
  }

  onTimeUpdate(callback) {
    this.timeUpdateCallbacks.push(callback);
  }

  onMetadata(callback) {
    this.metadataCallbacks.push(callback);
  }

  emitTimeUpdate() {
    const currentTime = this.getCurrentTime();

    this.timeUpdateCallbacks.forEach((callback) => {
      callback(currentTime);
    });
  }

  emitMetadata() {
    this.metadataCallbacks.forEach((callback) => {
      callback(this.getDuration());
    });
  }

  tryFallbackSource() {
    if (!this.audio) {
      return;
    }

    const fallback = this.audio.dataset.fallbackSrc || "";
    const current = this.audio.currentSrc || this.audio.src || "";

    if (fallback && !this.sourceFallbackUsed && current !== fallback) {
      this.sourceFallbackUsed = true;
      this.audio.src = fallback;
      this.audio.load();

      if (this.statusLabel) {
        this.statusLabel.textContent = "Preview audio failed. Trying fallback media source...";
      }

      return;
    }

    this.disablePlayer("Audio source is unavailable or browser cannot play this format.");
  }

  async toggle() {
    if (!this.audio || !this.audio.src) {
      this.disablePlayer("Audio source is missing.");
      return;
    }

    try {
      if (this.audio.paused) {
        await this.audio.play();
      } else {
        this.audio.pause();
      }
    } catch (_error) {
      this.disablePlayer("Browser blocked playback or audio source is unavailable.");
    }
  }

  jumpTo(seconds, shouldPlay = false) {
    if (!this.audio || !Number.isFinite(seconds)) {
      return;
    }

    this.audio.currentTime = Math.max(0, Math.min(seconds, this.getDuration() || seconds));
    this.updateUi();
    this.emitTimeUpdate();

    if (shouldPlay && this.audio.paused) {
      this.toggle();
    }
  }

  seekRelative(delta) {
    if (!this.audio) {
      return;
    }

    this.jumpTo(this.audio.currentTime + delta);
  }

  seekFromPointer(event) {
    if (!this.audio || !this.progressTrack || !Number.isFinite(this.audio.duration)) {
      return;
    }

    const rect = this.progressTrack.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));

    this.jumpTo(ratio * this.audio.duration);
  }

  getCurrentTime() {
    return this.audio ? this.audio.currentTime : 0;
  }

  getDuration() {
    if (!this.audio || !Number.isFinite(this.audio.duration)) {
      return 0;
    }

    return this.audio.duration;
  }

  getSourceUrl() {
    return this.audio?.currentSrc || this.audio?.src || "";
  }

  updateUi() {
    if (!this.audio) {
      return;
    }

    const current = this.audio.currentTime || 0;
    const duration = this.getDuration();
    const progress = duration > 0 ? (current / duration) * 100 : 0;

    if (this.currentTimeLabel) {
      this.currentTimeLabel.textContent = TimeFormatter.format(current);
    }

    if (this.durationLabel) {
      this.durationLabel.textContent = TimeFormatter.format(duration);
    }

    if (this.progressFill) {
      const progressRatio = Math.max(0, Math.min(1, progress / 100));
      this.progressFill.style.transform = `scaleX(${progressRatio})`;
    }

    if (this.progressHandle) {
      this.progressHandle.style.left = `${progress}%`;
    }

    if (this.progressTrack) {
      this.progressTrack.setAttribute("aria-valuenow", String(Math.round(progress)));
      this.progressTrack.setAttribute(
        "aria-valuetext",
        `${TimeFormatter.format(current)} of ${TimeFormatter.format(duration)}`
      );
    }
  }

  updatePlayState(isPlaying) {
    if (this.playIcon) {
      this.playIcon.textContent = isPlaying ? "Pause" : "Play";
    }

    if (this.playButton) {
      this.playButton.classList.toggle("is-playing", isPlaying);
      this.playButton.setAttribute("aria-pressed", isPlaying ? "true" : "false");
      this.playButton.setAttribute("aria-label", isPlaying ? "Pause audio" : "Play audio");
    }
  }

  disablePlayer(message) {
    if (this.statusLabel) {
      this.statusLabel.textContent = message;
    }

    this.playButton?.setAttribute("disabled", "disabled");
    this.skipBackButton?.setAttribute("disabled", "disabled");
    this.skipForwardButton?.setAttribute("disabled", "disabled");
    this.playbackRateSelect?.setAttribute("disabled", "disabled");
    this.progressTrack?.setAttribute("aria-disabled", "true");
  }
}

class WaveformRenderer {
  constructor(audioPlayer, segmentsProvider) {
    this.audioPlayer = audioPlayer;
    this.segmentsProvider = segmentsProvider;

    this.canvas = document.getElementById("waveformCanvas");
    this.playhead = document.getElementById("waveformPlayhead");
    this.segmentHighlight = document.getElementById("waveformSegmentHighlight");
    this.status = document.getElementById("waveformStatus");
    this.container = document.getElementById("waveformMount");

    this.ctx = this.canvas?.getContext("2d") || null;
    this.peaks = [];
    this.duration = 0;
    this.ready = false;

    this.bindEvents();
  }

  bindEvents() {
    if (!this.canvas || !this.container) {
      return;
    }

    this.container.addEventListener("click", (event) => {
      this.handleClick(event);
    });

    this.audioPlayer.onTimeUpdate((time) => {
      this.updatePlayhead(time);
    });

    this.audioPlayer.onMetadata((duration) => {
      this.duration = duration;
      this.updatePlayhead(this.audioPlayer.getCurrentTime());
      this.draw();
    });

    window.addEventListener("resize", () => {
      this.resizeCanvas();
      this.draw();
    });
  }

  async load() {
    if (!this.canvas || !this.ctx) {
      return;
    }

    const sourceUrl = this.audioPlayer.getSourceUrl();

    if (!sourceUrl) {
      this.setStatus("Waveform unavailable: missing audio source.");
      return;
    }

    try {
      this.setStatus("Building waveform locally...");
      this.resizeCanvas();

      const response = await fetch(sourceUrl);

      if (!response.ok) {
        throw new Error("Cannot fetch media file.");
      }

      const arrayBuffer = await response.arrayBuffer();
      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      const audioContext = new AudioContextClass();
      const audioBuffer = await audioContext.decodeAudioData(arrayBuffer);

      this.duration = audioBuffer.duration;
      this.peaks = this.computePeaks(audioBuffer, Math.max(800, this.canvas.width));
      this.ready = true;

      await audioContext.close();

      this.setStatus("");
      this.draw();
    } catch (_error) {
      this.ready = false;
      this.setStatus("Waveform preview is not available for this format. Audio sync still works.");
      this.drawFallback();
    }
  }

  computePeaks(audioBuffer, width) {
    const channelData = audioBuffer.getChannelData(0);
    const samplesPerPixel = Math.max(1, Math.floor(channelData.length / width));
    const peaks = [];

    for (let x = 0; x < width; x += 1) {
      const start = x * samplesPerPixel;
      const end = Math.min(start + samplesPerPixel, channelData.length);

      let min = 1;
      let max = -1;

      for (let i = start; i < end; i += 1) {
        const value = channelData[i];

        if (value < min) {
          min = value;
        }

        if (value > max) {
          max = value;
        }
      }

      peaks.push({ min, max });
    }

    return peaks;
  }

  resizeCanvas() {
    if (!this.canvas || !this.container) {
      return;
    }

    const rect = this.container.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;

    this.canvas.width = Math.max(300, Math.floor(rect.width * dpr));
    this.canvas.height = Math.floor(120 * dpr);
    this.canvas.style.width = `${Math.max(300, rect.width)}px`;
    this.canvas.style.height = "120px";

    if (this.ctx) {
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
  }

  draw() {
    if (!this.canvas || !this.ctx || !this.ready || this.peaks.length === 0) {
      return;
    }

    const rect = this.canvas.getBoundingClientRect();
    const width = rect.width;
    const height = rect.height;
    const center = height / 2;

    this.ctx.clearRect(0, 0, width, height);
    this.drawSegments(width, height);

    const barWidth = Math.max(1, width / this.peaks.length);
    const gradient = this.ctx.createLinearGradient(0, 0, width, 0);

    gradient.addColorStop(0, "rgba(214, 180, 106, 0.55)");
    gradient.addColorStop(0.55, "rgba(184, 138, 45, 0.85)");
    gradient.addColorStop(1, "rgba(143, 106, 34, 0.72)");

    this.ctx.fillStyle = gradient;

    this.peaks.forEach((peak, index) => {
      const peakHeight = Math.max(2, (peak.max - peak.min) * height * 0.42);
      const x = index * barWidth;
      const y = center - peakHeight / 2;

      this.ctx.fillRect(x, y, Math.max(1, barWidth * 0.72), peakHeight);
    });

    this.updatePlayhead(this.audioPlayer.getCurrentTime());
  }

  drawSegments(width, height) {
    const duration = this.duration || this.audioPlayer.getDuration();

    if (!duration) {
      return;
    }

    const segments = this.segmentsProvider();

    segments.forEach((segment) => {
      const start = Number(segment.dataset.start || "0");
      const end = Number(segment.dataset.end || start);
      const quality = segment.dataset.quality || "normal";
      const retryState = segment.dataset.retryState || "";

      const x = (start / duration) * width;
      const w = Math.max(1, ((end - start) / duration) * width);

      if (retryState === "improved") {
        this.ctx.fillStyle = "rgba(111, 140, 95, 0.18)";
      } else if (quality === "danger") {
        this.ctx.fillStyle = "rgba(182, 93, 76, 0.12)";
      } else if (quality === "warning") {
        this.ctx.fillStyle = "rgba(184, 138, 45, 0.13)";
      } else {
        this.ctx.fillStyle = "rgba(111, 140, 95, 0.07)";
      }

      this.ctx.fillRect(x, 0, w, height);
    });
  }

  drawFallback() {
    if (!this.canvas || !this.ctx) {
      return;
    }

    this.resizeCanvas();

    const rect = this.canvas.getBoundingClientRect();
    const width = rect.width;
    const height = rect.height;

    this.ctx.clearRect(0, 0, width, height);

    for (let x = 0; x < width; x += 10) {
      const ratio = Math.sin(x * 0.07) * 0.5 + 0.5;
      const barHeight = 12 + ratio * 60;

      this.ctx.fillStyle = "rgba(184, 138, 45, 0.22)";
      this.ctx.fillRect(x, height / 2 - barHeight / 2, 3, barHeight);
    }
  }

  updatePlayhead(time) {
    if (!this.playhead) {
      return;
    }

    const duration = this.duration || this.audioPlayer.getDuration();

    if (!duration) {
      this.playhead.style.left = "0%";
      return;
    }

    const progress = Math.min(100, Math.max(0, (time / duration) * 100));
    this.playhead.style.left = `${progress}%`;
  }

  updateActiveSegment(segmentCard) {
    if (!this.segmentHighlight || !segmentCard) {
      return;
    }

    const duration = this.duration || this.audioPlayer.getDuration();

    if (!duration) {
      return;
    }

    const start = Number(segmentCard.dataset.start || "0");
    const end = Number(segmentCard.dataset.end || start);

    this.segmentHighlight.style.left = `${(start / duration) * 100}%`;
    this.segmentHighlight.style.width = `${Math.max(0.3, ((end - start) / duration) * 100)}%`;
  }

  handleClick(event) {
    const duration = this.duration || this.audioPlayer.getDuration();

    if (!duration || !this.container) {
      return;
    }

    const rect = this.container.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));

    this.audioPlayer.jumpTo(ratio * duration);
  }

  setStatus(message) {
    if (!this.status) {
      return;
    }

    this.status.textContent = message;
    this.status.classList.toggle("hidden", !message);
  }
}

class SpeakerManager {
  constructor(editor) {
    this.editor = editor;
    this.popover = document.getElementById("speakerPopover");
    this.input = document.getElementById("speakerNameInput");
    this.saveButton = document.getElementById("saveSpeakerName");
    this.applyAllButton = document.getElementById("applySpeakerNameAll");
    this.cancelButton = document.getElementById("cancelSpeakerName");

    this.activeButton = null;
    this.activeSegment = null;
    this.originalSpeaker = null;

    this.bindEvents();
  }

  bindEvents() {
    this.saveButton?.addEventListener("click", () => this.save(false));
    this.applyAllButton?.addEventListener("click", () => this.save(true));
    this.cancelButton?.addEventListener("click", () => this.close());

    this.input?.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        this.save(false);
      }

      if (event.key === "Escape") {
        event.preventDefault();
        this.close();
      }
    });

    document.addEventListener("click", (event) => {
      if (!this.popover || this.popover.classList.contains("hidden")) {
        return;
      }

      const clickedInsidePopover = this.popover.contains(event.target);
      const clickedSpeaker = event.target.closest("[data-role='speaker']");

      if (!clickedInsidePopover && !clickedSpeaker) {
        this.close();
      }
    });
  }

  open(button, segmentCard) {
    if (!this.popover || !this.input) {
      return;
    }

    this.activeButton = button;
    this.activeSegment = segmentCard;
    this.originalSpeaker = segmentCard.dataset.speaker || "SPEAKER_UNKNOWN";

    this.input.value = this.originalSpeaker;

    const rect = button.getBoundingClientRect();

    this.popover.style.left = `${rect.left + window.scrollX}px`;
    this.popover.style.top = `${rect.bottom + window.scrollY + 10}px`;

    this.popover.classList.remove("hidden");
    this.popover.setAttribute("aria-hidden", "false");

    this.input.focus();
    this.input.select();
  }

  save(applyToAll) {
    const nextName = TextUtils.normalizeSpace(this.input?.value || "");

    if (!nextName || !this.activeSegment) {
      this.close();
      return;
    }

    if (applyToAll) {
      this.editor.renameSpeakerEverywhere(this.originalSpeaker, nextName);
    } else {
      this.editor.renameSpeaker(this.activeSegment, nextName);
    }

    this.editor.commitEdit();
    this.editor.rebuildSpeakerUi();
    this.close();
  }

  close() {
    this.popover?.classList.add("hidden");
    this.popover?.setAttribute("aria-hidden", "true");

    this.activeButton = null;
    this.activeSegment = null;
    this.originalSpeaker = null;
  }
}

class SpeakerFilter {
  constructor(editor) {
    this.editor = editor;
    this.container = document.getElementById("speakerFilterList");
    this.resetButton = document.getElementById("speakerFilterReset");
    this.activeSpeaker = "all";
    this.speakerColorMap = new Map();

    this.bindEvents();
  }

  bindEvents() {
    this.resetButton?.addEventListener("click", () => {
      this.setActiveSpeaker("all");
    });

    this.container?.addEventListener("click", (event) => {
      const button = event.target.closest("[data-speaker-filter]");

      if (!button) {
        return;
      }

      this.setActiveSpeaker(button.dataset.speakerFilter || "all");
    });
  }

  rebuild() {
    if (!this.container) {
      return;
    }

    const counts = new Map();

    this.editor.getSegments().forEach((segment) => {
      const speaker = segment.dataset.speaker || "SPEAKER_UNKNOWN";
      counts.set(speaker, (counts.get(speaker) || 0) + 1);
    });

    const speakers = [...counts.keys()].sort((a, b) => a.localeCompare(b));

    speakers.forEach((speaker, index) => {
      if (!this.speakerColorMap.has(speaker)) {
        this.speakerColorMap.set(speaker, index % 8);
      }
    });

    this.applySpeakerColors();

    if (speakers.length === 0) {
      this.container.innerHTML = `<p class="muted">No speakers detected.</p>`;
      return;
    }

    this.container.innerHTML = speakers
      .map((speaker) => {
        const colorIndex = this.speakerColorMap.get(speaker) || 0;
        const activeClass = this.activeSpeaker === speaker ? "is-active" : "";

        return `
          <button
            class="speaker-filter-button speaker-color-${colorIndex} ${activeClass}"
            type="button"
            data-speaker-filter="${TextUtils.escapeHtml(speaker)}">
            <span>${TextUtils.escapeHtml(speaker)}</span>
            <strong>${counts.get(speaker)}</strong>
          </button>
        `;
      })
      .join("");

    this.editor.applyFilters();
  }

  applySpeakerColors() {
    this.editor.getSegments().forEach((segment) => {
      const speaker = segment.dataset.speaker || "SPEAKER_UNKNOWN";
      const colorIndex = this.speakerColorMap.get(speaker) || 0;
      const speakerButton = segment.querySelector("[data-role='speaker']");

      segment.dataset.speakerColor = String(colorIndex);

      for (let index = 0; index < 8; index += 1) {
        segment.classList.remove(`speaker-color-${index}`);
        speakerButton?.classList.remove(`speaker-color-${index}`);
      }

      segment.classList.add(`speaker-color-${colorIndex}`);
      speakerButton?.classList.add(`speaker-color-${colorIndex}`);
    });
  }

  setActiveSpeaker(speaker) {
    this.activeSpeaker = speaker || "all";

    this.resetButton?.classList.toggle("is-active", this.activeSpeaker === "all");

    this.container?.querySelectorAll("[data-speaker-filter]").forEach((button) => {
      button.classList.toggle("is-active", button.dataset.speakerFilter === this.activeSpeaker);
    });

    this.editor.applyFilters();
  }
}

class ReviewFilter {
  constructor(editor) {
    this.editor = editor;
    this.activeFilter = "all";
    this.container = document.getElementById("reviewFilterList");
    this.resetButton = document.getElementById("reviewFilterReset");

    this.bindEvents();
  }

  bindEvents() {
    this.resetButton?.addEventListener("click", () => {
      this.setActiveFilter("all");
    });

    this.container?.addEventListener("click", (event) => {
      const button = event.target.closest("[data-review-filter]");

      if (!button) {
        return;
      }

      this.setActiveFilter(button.dataset.reviewFilter || "all");
    });
  }

  setActiveFilter(filterName) {
    this.activeFilter = filterName || "all";

    this.resetButton?.classList.toggle("is-active", this.activeFilter === "all");

    this.container?.querySelectorAll("[data-review-filter]").forEach((button) => {
      button.classList.toggle("is-active", button.dataset.reviewFilter === this.activeFilter);
    });

    this.editor.applyFilters();
  }

  matches(segment) {
    if (this.activeFilter === "all") {
      return true;
    }

    if (this.activeFilter === "retry-improved") {
      return segment.dataset.retryState === "improved";
    }

    return segment.dataset.quality === this.activeFilter;
  }
}

class IssueNavigator {
  constructor(editor) {
    this.editor = editor;
    this.button = document.getElementById("nextIssueButton");
    this.index = -1;

    this.bindEvents();
    this.updateButtonState();
  }

  bindEvents() {
    this.button?.addEventListener("click", () => {
      this.goToNextIssue();
    });

    document.querySelectorAll("[data-priority-segment-id], [data-priority-start]").forEach((button) => {
      button.addEventListener("click", () => {
        this.goToSegmentByPriorityButton(button);
      });
    });
  }

  getIssueSegments() {
    const visible = this.editor
      .getSegments()
      .filter((segment) => !segment.classList.contains("segment-hidden"));

    const issues = visible.filter((segment) => this.isIssue(segment));

    if (issues.length > 0) {
      return issues;
    }

    return this.editor.getSegments().filter((segment) => this.isIssue(segment));
  }

  isIssue(segment) {
    return (
      segment.dataset.quality === "warning" ||
      segment.dataset.quality === "danger" ||
      segment.dataset.retryState === "improved"
    );
  }

  goToNextIssue() {
    const issues = this.getIssueSegments();

    if (issues.length === 0) {
      this.flashButton("No issues");
      return;
    }

    this.index = (this.index + 1) % issues.length;
    this.editor.focusSegment(issues[this.index], { seek: true, scroll: true });
  }

  goToSegmentByPriorityButton(button) {
    const id = button.dataset.prioritySegmentId;
    const start = Number(button.dataset.priorityStart || "NaN");

    let target = null;

    if (id) {
      target = this.editor.getSegments().find((segment) => segment.dataset.segmentId === id);
    }

    if (!target && Number.isFinite(start)) {
      target = this.editor
        .getSegments()
        .find((segment) => Math.abs(Number(segment.dataset.start || 0) - start) < 0.35);
    }

    if (target) {
      this.editor.focusSegment(target, { seek: true, scroll: true });
    }
  }

  updateButtonState() {
    if (!this.button) {
      return;
    }

    const count = this.getIssueSegments().length;

    this.button.disabled = count === 0;
    this.button.dataset.issueCount = String(count);

    if (count > 0) {
      this.button.textContent = `Next Issue (${count})`;
    } else {
      this.button.textContent = "Next Issue";
    }
  }

  flashButton(label) {
    if (!this.button) {
      return;
    }

    const original = this.button.textContent;

    this.button.textContent = label;

    window.setTimeout(() => {
      this.button.textContent = original;
    }, 1100);
  }
}

class RetryHighlighter {
  constructor(editor, analysisData) {
    this.editor = editor;
    this.analysisData = analysisData || {};
  }

  apply() {
    const retryReport =
      this.analysisData.retry_report ||
      this.analysisData.quality_summary?.retry_report ||
      {};

    const items = Array.isArray(retryReport.items) ? retryReport.items : [];

    items
      .filter((item) => item && item.replaced)
      .forEach((item) => {
        const start = Number(item.start);
        const end = Number(item.end);

        this.editor.getSegments().forEach((segment) => {
          const segStart = Number(segment.dataset.start || "0");
          const segEnd = Number(segment.dataset.end || segStart);

          if (this.overlaps(segStart, segEnd, start, end)) {
            segment.dataset.retryState = "improved";
            segment.classList.add("retry-improved");

            const retryBadge = segment.querySelector("[data-role='retry-badge']");

            if (retryBadge) {
              retryBadge.classList.remove("hidden");
            }
          }
        });
      });
  }

  overlaps(aStart, aEnd, bStart, bEnd) {
    if (!Number.isFinite(bStart) || !Number.isFinite(bEnd)) {
      return false;
    }

    return Math.max(0, Math.min(aEnd, bEnd) - Math.max(aStart, bStart)) > 0.01;
  }
}

class QualityManager {
  constructor(editor) {
    this.editor = editor;
    this.scoreElement = document.getElementById("editorQualityScore");
    this.summaryElement = document.getElementById("editorQualitySummary");
  }

  refreshFromSegments() {
    const segments = this.editor.getSegments();
    const warning = segments.filter((segment) => segment.dataset.quality === "warning").length;
    const danger = segments.filter((segment) => segment.dataset.quality === "danger").length;
    const retryImproved = segments.filter((segment) => segment.dataset.retryState === "improved").length;
    const score = Math.max(0, Math.round(100 - warning * 4 - danger * 9 + retryImproved * 2));

    if (this.scoreElement && this.scoreElement.textContent.trim() === "—") {
      this.scoreElement.textContent = String(score);
    }

    if (this.summaryElement && !this.summaryElement.textContent.trim()) {
      this.summaryElement.textContent = `${warning + danger} segments need review. ${retryImproved} segments were improved by retry.`;
    }
  }
}

class TranscriptEditor {
  constructor() {
    this.analysisData = EditorAnalysisData.read();

    this.root = document.getElementById("transcriptEditor");
    this.segmentsContainer = document.getElementById("segments");
    this.searchInput = document.getElementById("transcriptSearch");
    this.searchCounter = document.getElementById("searchCounter");
    this.downloadButton = document.getElementById("downloadEdited");
    this.copyButton = document.getElementById("copyEdited");

    this.audioPlayer = new AudioPlayer();
    this.history = new HistoryManager();
    this.speakerManager = new SpeakerManager(this);
    this.speakerFilter = new SpeakerFilter(this);
    this.reviewFilter = new ReviewFilter(this);
    this.qualityManager = new QualityManager(this);
    this.retryHighlighter = new RetryHighlighter(this, this.analysisData);
    this.waveform = new WaveformRenderer(this.audioPlayer, () => this.getSegments());
    this.issueNavigator = null;
    this.workspace = null;

    this.activeSegment = null;
    this.inputHistoryTimer = null;
    this.lastSearchQuery = "";

    if (!this.root || !this.segmentsContainer) {
      return;
    }

    this.bindEvents();
    this.retryHighlighter.apply();
    this.rebuildSpeakerUi();
    this.qualityManager.refreshFromSegments();
    this.history.capture(this.serialize());
    this.issueNavigator = new IssueNavigator(this);
    this.applyFilters();
    this.workspace = new TranscriptWorkspaceSync(this, this.analysisData.workspace || {});
    void this.workspace.initialize();

    window.setTimeout(() => {
      this.waveform.load();
    }, 250);
  }

  bindEvents() {
    this.audioPlayer.onTimeUpdate((currentTime) => {
      this.syncActiveSegment(currentTime);
    });

    this.segmentsContainer.addEventListener("click", (event) => {
      this.handleSegmentClick(event);
    });

    this.segmentsContainer.addEventListener("keydown", (event) => {
      this.handleSegmentKeydown(event);
    });

    this.segmentsContainer.addEventListener("input", (event) => {
      if (event.target.closest("[data-role='segment-text']")) {
        this.scheduleHistoryCapture();
        this.workspace?.markChanged();
      }
    });

    this.segmentsContainer.addEventListener("focusin", (event) => {
      const textEl = event.target.closest("[data-role='segment-text']");

      if (textEl) {
        this.clearHighlightsForTextElement(textEl, false);
      }
    });

    this.segmentsContainer.addEventListener("focusout", (event) => {
      const textEl = event.target.closest("[data-role='segment-text']");

      if (textEl && this.lastSearchQuery) {
        window.setTimeout(() => this.applySearch(this.lastSearchQuery), 0);
      }
    });

    this.searchInput?.addEventListener("input", () => {
      this.applySearch(this.searchInput.value);
    });

    this.downloadButton?.addEventListener("click", () => {
      this.openExportModal();
    });

    this.copyButton?.addEventListener("click", async () => {
      await this.copyEditedText();
    });

    document.addEventListener("keydown", (event) => {
      this.handleGlobalKeydown(event);
    });
  }

  getSegments() {
    return [...this.segmentsContainer.querySelectorAll(".segment-card")];
  }

  getVisibleSegments() {
    return this.getSegments().filter((segment) => !segment.classList.contains("segment-hidden"));
  }

  handleGlobalKeydown(event) {
    const isMod = event.ctrlKey || event.metaKey;

    if (isMod && event.code === "Space") {
      event.preventDefault();
      this.audioPlayer.toggle();
      return;
    }

    if (isMod && event.key.toLowerCase() === "f") {
      event.preventDefault();
      this.searchInput?.focus();
      this.searchInput?.select();
      return;
    }

    if (isMod && event.key.toLowerCase() === "s") {
      event.preventDefault();
      void this.workspace?.flushNow();
      return;
    }

    if (isMod && event.key.toLowerCase() === "z" && !event.shiftKey) {
      event.preventDefault();
      this.undo();
      return;
    }

    if (
      (isMod && event.key.toLowerCase() === "z" && event.shiftKey) ||
      (isMod && event.key.toLowerCase() === "y")
    ) {
      event.preventDefault();
      this.redo();
    }
  }

  handleSegmentClick(event) {
    const speakerButton = event.target.closest("[data-role='speaker']");
    const segmentCard = event.target.closest(".segment-card");

    if (!segmentCard) {
      return;
    }

    if (speakerButton) {
      event.preventDefault();
      event.stopPropagation();
      this.speakerManager.open(speakerButton, segmentCard);
      return;
    }

    const shouldSeek =
      event.target.closest("[data-role='seek']") ||
      event.target.closest("[data-role='segment-text']") ||
      event.target.closest(".segment-card");

    if (shouldSeek) {
      this.focusSegment(segmentCard, { seek: true, scroll: false });
    }
  }

  handleSegmentKeydown(event) {
    const textEl = event.target.closest("[data-role='segment-text']");

    if (!textEl) {
      return;
    }

    const segmentCard = textEl.closest(".segment-card");

    if (!segmentCard) {
      return;
    }

    if (event.key === "Enter") {
      event.preventDefault();
      this.clearHighlightsForTextElement(textEl, true);
      this.splitSegment(segmentCard, CaretManager.getOffset(textEl));
      return;
    }

    if (event.key === "Backspace" && CaretManager.isAtStart(textEl)) {
      const previous = segmentCard.previousElementSibling;

      if (previous?.classList.contains("segment-card")) {
        event.preventDefault();
        this.mergeWithPrevious(segmentCard);
      }
    }
  }

  serialize() {
    return this.getSegments().map((card, index) => {
      const textEl = card.querySelector("[data-role='segment-text']");
      const speaker = card.dataset.speaker || "SPEAKER_UNKNOWN";

      return {
        index,
        id: card.dataset.segmentId || String(index + 1),
        start: Number(card.dataset.start || "0"),
        end: Number(card.dataset.end || card.dataset.start || "0"),
        speaker,
        originalSpeaker: card.dataset.originalSpeaker || speaker,
        quality: card.dataset.quality || "normal",
        reviewPriority: card.dataset.reviewPriority || card.dataset.quality || "normal",
        retryState: card.dataset.retryState || "",
        qualityFlags: card.dataset.qualityFlags || "",
        avgLogprob: card.dataset.avgLogprob || "",
        noSpeechProb: card.dataset.noSpeechProb || "",
        compressionRatio: card.dataset.compressionRatio || "",
        text: TextUtils.normalizeSpace(textEl?.textContent || ""),
      };
    });
  }

  toApiSegments() {
    const optionalNumber = (value) => {
      if (value === "" || value === null || value === undefined) {
        return null;
      }
      const number = Number(value);
      return Number.isFinite(number) ? number : null;
    };

    return this.serialize().map((segment) => ({
      id: String(segment.id),
      start: segment.start,
      end: segment.end,
      text: segment.text,
      speaker: segment.speaker === "SPEAKER_UNKNOWN" ? null : segment.speaker,
      source_speaker:
        segment.originalSpeaker === "SPEAKER_UNKNOWN" ? null : segment.originalSpeaker,
      quality: segment.quality,
      review_priority: segment.reviewPriority,
      retry_state: segment.retryState,
      quality_flags: String(segment.qualityFlags || "")
        .split(",")
        .map((value) => value.trim())
        .filter(Boolean),
      avg_logprob: optionalNumber(segment.avgLogprob),
      no_speech_prob: optionalNumber(segment.noSpeechProb),
      compression_ratio: optionalNumber(segment.compressionRatio),
    }));
  }

  replaceFromWorkspace(segments, { resetHistory = false } = {}) {
    const snapshot = (Array.isArray(segments) ? segments : []).map((segment, index) => ({
      index,
      id: String(segment.id || `segment-${index + 1}`),
      start: Number(segment.start || 0),
      end: Number(segment.end || segment.start || 0),
      text: String(segment.text || ""),
      speaker: segment.speaker || "SPEAKER_UNKNOWN",
      originalSpeaker: segment.source_speaker || "SPEAKER_UNKNOWN",
      quality: segment.quality || "normal",
      reviewPriority: segment.review_priority || segment.quality || "normal",
      retryState: segment.retry_state || "",
      qualityFlags: Array.isArray(segment.quality_flags)
        ? segment.quality_flags.join(",")
        : String(segment.quality_flags || ""),
      avgLogprob: segment.avg_logprob ?? "",
      noSpeechProb: segment.no_speech_prob ?? "",
      compressionRatio: segment.compression_ratio ?? "",
    }));

    this.restore(snapshot);
    if (resetHistory) {
      this.history.reset(this.serialize());
    }
  }

  restore(snapshot) {
    this.history.restore(() => {
      this.segmentsContainer.innerHTML = snapshot
        .map((segment, index) => this.createSegmentHtml(segment, index))
        .join("");

      this.activeSegment = null;
      this.rebuildSpeakerUi();
      this.applySearch(this.lastSearchQuery);
      this.applyFilters();
      this.waveform.draw();
      this.issueNavigator?.updateButtonState();
    });
  }

  createSegmentHtml(segment, index) {
    const start = Number(segment.start || 0);
    const end = Number(segment.end || start);
    const speaker = segment.speaker || "SPEAKER_UNKNOWN";
    const text = segment.text || "";
    const quality = segment.quality || "normal";
    const qualityFlags = segment.qualityFlags || "";
    const retryState = segment.retryState || "";
    const retryHiddenClass = retryState === "improved" ? "" : "hidden";
    const retryClass = retryState === "improved" ? "retry-improved" : "";

    const flagChip = qualityFlags
      ? `<span class="flag-chip">${TextUtils.escapeHtml(qualityFlags.replaceAll(",", ", "))}</span>`
      : "";

    return `
      <article
        class="segment-card transcript-segment quality-${TextUtils.escapeHtml(quality)} ${retryClass}"
        data-segment-index="${index}"
        data-segment-id="${TextUtils.escapeHtml(segment.id || String(index + 1))}"
        data-start="${start}"
        data-end="${end}"
        data-speaker="${TextUtils.escapeHtml(speaker)}"
        data-original-speaker="${TextUtils.escapeHtml(segment.originalSpeaker || speaker)}"
        data-quality="${TextUtils.escapeHtml(quality)}"
        data-review-priority="${TextUtils.escapeHtml(segment.reviewPriority || quality)}"
        data-retry-state="${TextUtils.escapeHtml(retryState)}"
        data-quality-flags="${TextUtils.escapeHtml(qualityFlags)}"
        data-avg-logprob="${TextUtils.escapeHtml(segment.avgLogprob || "")}"
        data-no-speech-prob="${TextUtils.escapeHtml(segment.noSpeechProb || "")}"
        data-compression-ratio="${TextUtils.escapeHtml(segment.compressionRatio || "")}">

        <div class="segment-top">
          <button
            class="time-chip"
            type="button"
            data-role="seek"
            title="Jump to this timestamp">
            ${start.toFixed(2)}s → ${end.toFixed(2)}s
          </button>

          <button
            class="speaker-chip"
            type="button"
            data-role="speaker"
            title="Rename speaker">
            ${TextUtils.escapeHtml(speaker)}
          </button>

          <span class="priority-badge priority-badge--${TextUtils.escapeHtml(quality)}">
            ${TextUtils.escapeHtml(quality)}
          </span>

          <span class="priority-badge priority-badge--retry ${retryHiddenClass}" data-role="retry-badge">
            retry-improved
          </span>

          ${flagChip}
        </div>

        <div
          class="segment-text"
          data-role="segment-text"
          contenteditable="true"
          role="textbox"
          aria-multiline="true"
          aria-label="Transcript segment ${index + 1}"
          spellcheck="true">${TextUtils.escapeHtml(text)}</div>
      </article>
    `;
  }

  captureHistory() {
    this.history.capture(this.serialize());
  }

  commitEdit() {
    this.captureHistory();
    this.workspace?.markChanged({ persistImmediately: true });
  }

  scheduleHistoryCapture() {
    window.clearTimeout(this.inputHistoryTimer);

    this.inputHistoryTimer = window.setTimeout(() => {
      this.captureHistory();
    }, 500);
  }

  undo() {
    const snapshot = this.history.undo(this.serialize());

    if (snapshot) {
      this.restore(snapshot);
      this.workspace?.markChanged({ persistImmediately: true });
    }
  }

  redo() {
    const snapshot = this.history.redo();

    if (snapshot) {
      this.restore(snapshot);
      this.workspace?.markChanged({ persistImmediately: true });
    }
  }

  splitSegment(segmentCard, caretOffset) {
    const textEl = segmentCard.querySelector("[data-role='segment-text']");
    const text = textEl?.textContent || "";

    if (!textEl || caretOffset <= 0 || caretOffset >= text.length) {
      return;
    }

    const before = TextUtils.normalizeSpace(text.slice(0, caretOffset));
    const after = TextUtils.normalizeSpace(text.slice(caretOffset));

    if (!before || !after) {
      return;
    }

    const start = Number(segmentCard.dataset.start || "0");
    const end = Number(segmentCard.dataset.end || start);
    const ratio = caretOffset / text.length;
    const splitTime = start + (end - start) * ratio;

    const speaker = segmentCard.dataset.speaker || "SPEAKER_UNKNOWN";
    const originalSpeaker = segmentCard.dataset.originalSpeaker || speaker;
    const quality = segmentCard.dataset.quality || "normal";
    const qualityFlags = segmentCard.dataset.qualityFlags || "";
    const retryState = segmentCard.dataset.retryState || "";

    textEl.textContent = before;
    segmentCard.dataset.end = String(splitTime);

    const timeChip = segmentCard.querySelector("[data-role='seek']");

    if (timeChip) {
      timeChip.textContent = `${start.toFixed(2)}s → ${splitTime.toFixed(2)}s`;
    }

    const newSegment = {
      id: this.newSegmentId(),
      start: splitTime,
      end,
      speaker,
      originalSpeaker,
      quality,
      reviewPriority: segmentCard.dataset.reviewPriority || quality,
      qualityFlags,
      retryState,
      avgLogprob: segmentCard.dataset.avgLogprob || "",
      noSpeechProb: segmentCard.dataset.noSpeechProb || "",
      compressionRatio: segmentCard.dataset.compressionRatio || "",
      text: after,
    };

    segmentCard.insertAdjacentHTML(
      "afterend",
      this.createSegmentHtml(newSegment, this.getSegmentIndex(segmentCard) + 1)
    );

    const inserted = segmentCard.nextElementSibling;
    const insertedText = inserted?.querySelector("[data-role='segment-text']");

    insertedText?.focus();
    CaretManager.setOffset(insertedText, 0);

    this.renumberSegments();
    this.rebuildSpeakerUi();
    this.commitEdit();
    this.applyFilters();
    this.waveform.draw();
    this.issueNavigator?.updateButtonState();
  }

  mergeWithPrevious(segmentCard) {
    const previous = segmentCard.previousElementSibling;

    if (!previous?.classList.contains("segment-card")) {
      return;
    }

    const currentTextEl = segmentCard.querySelector("[data-role='segment-text']");
    const previousTextEl = previous.querySelector("[data-role='segment-text']");

    if (!currentTextEl || !previousTextEl) {
      return;
    }

    this.clearHighlightsForTextElement(currentTextEl, true);
    this.clearHighlightsForTextElement(previousTextEl, true);

    const previousText = TextUtils.normalizeSpace(previousTextEl.textContent || "");
    const currentText = TextUtils.normalizeSpace(currentTextEl.textContent || "");
    const mergedText = TextUtils.normalizeSpace(`${previousText} ${currentText}`);

    previousTextEl.textContent = mergedText;
    previous.dataset.end = segmentCard.dataset.end || previous.dataset.end;
    this.mergeSegmentMetadata(previous, segmentCard);

    const start = Number(previous.dataset.start || "0");
    const end = Number(previous.dataset.end || start);
    const timeChip = previous.querySelector("[data-role='seek']");

    if (timeChip) {
      timeChip.textContent = `${start.toFixed(2)}s → ${end.toFixed(2)}s`;
    }

    segmentCard.remove();

    previousTextEl.focus();
    CaretManager.setOffset(previousTextEl, previousText.length + 1);

    this.renumberSegments();
    this.rebuildSpeakerUi();
    this.commitEdit();
    this.applyFilters();
    this.waveform.draw();
    this.issueNavigator?.updateButtonState();
  }

  mergeSegmentMetadata(target, source) {
    const rank = { normal: 0, warning: 1, danger: 2 };
    const higherRisk = (left, right) =>
      (rank[right] || 0) > (rank[left] || 0) ? right : left;
    const quality = higherRisk(
      target.dataset.quality || "normal",
      source.dataset.quality || "normal"
    );
    const reviewPriority = higherRisk(
      target.dataset.reviewPriority || target.dataset.quality || "normal",
      source.dataset.reviewPriority || source.dataset.quality || "normal"
    );
    const qualityFlags = [...new Set(
      `${target.dataset.qualityFlags || ""},${source.dataset.qualityFlags || ""}`
        .split(",")
        .map((value) => value.trim())
        .filter(Boolean)
    )];
    const combineNumber = (left, right, reducer) => {
      const values = [left, right]
        .filter((value) => value !== "" && value !== null && value !== undefined)
        .map(Number)
        .filter(Number.isFinite);
      return values.length ? String(values.reduce(reducer)) : "";
    };

    target.dataset.quality = quality;
    target.dataset.reviewPriority = reviewPriority;
    target.dataset.qualityFlags = qualityFlags.join(",");
    target.dataset.retryState =
      target.dataset.retryState === "improved" || source.dataset.retryState === "improved"
        ? "improved"
        : target.dataset.retryState || source.dataset.retryState || "";
    target.dataset.avgLogprob = combineNumber(
      target.dataset.avgLogprob,
      source.dataset.avgLogprob,
      (left, right) => Math.min(left, right)
    );
    target.dataset.noSpeechProb = combineNumber(
      target.dataset.noSpeechProb,
      source.dataset.noSpeechProb,
      (left, right) => Math.max(left, right)
    );
    target.dataset.compressionRatio = combineNumber(
      target.dataset.compressionRatio,
      source.dataset.compressionRatio,
      (left, right) => Math.max(left, right)
    );

    target.classList.remove("quality-normal", "quality-warning", "quality-danger");
    target.classList.add(`quality-${quality}`);
    target.classList.toggle("retry-improved", target.dataset.retryState === "improved");

    const priorityBadge = target.querySelector(
      ".priority-badge:not(.priority-badge--retry)"
    );
    if (priorityBadge) {
      priorityBadge.className = `priority-badge priority-badge--${quality}`;
      priorityBadge.textContent = quality;
    }

    const retryBadge = target.querySelector("[data-role='retry-badge']");
    retryBadge?.classList.toggle("hidden", target.dataset.retryState !== "improved");

    let flagChip = target.querySelector(".flag-chip");
    if (qualityFlags.length) {
      if (!flagChip) {
        flagChip = document.createElement("span");
        flagChip.className = "flag-chip";
        target.querySelector(".segment-top")?.appendChild(flagChip);
      }
      flagChip.textContent = qualityFlags.join(", ");
    } else {
      flagChip?.remove();
    }
  }

  getSegmentIndex(segmentCard) {
    return this.getSegments().indexOf(segmentCard);
  }

  newSegmentId() {
    const value = window.crypto?.randomUUID?.() ||
      `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
    return `segment-${value}`;
  }

  renumberSegments() {
    this.getSegments().forEach((card, index) => {
      card.dataset.segmentIndex = String(index);
    });
  }

  renameSpeaker(segmentCard, nextName) {
    segmentCard.dataset.speaker = nextName;

    const button = segmentCard.querySelector("[data-role='speaker']");

    if (button) {
      button.textContent = nextName;
    }
  }

  renameSpeakerEverywhere(oldName, nextName) {
    this.getSegments().forEach((card) => {
      if ((card.dataset.speaker || "SPEAKER_UNKNOWN") === oldName) {
        this.renameSpeaker(card, nextName);
      }
    });
  }

  rebuildSpeakerUi() {
    this.speakerFilter.rebuild();
  }

  applyFilters() {
    this.getSegments().forEach((segment) => {
      const speaker = segment.dataset.speaker || "SPEAKER_UNKNOWN";
      const speakerMatches =
        this.speakerFilter.activeSpeaker === "all" ||
        speaker === this.speakerFilter.activeSpeaker;

      const reviewMatches = this.reviewFilter.matches(segment);

      segment.classList.toggle("segment-hidden", !(speakerMatches && reviewMatches));
    });

    this.issueNavigator?.updateButtonState();
  }

  syncActiveSegment(currentTime) {
    const active = this.getVisibleSegments().find((card) => {
      const start = Number(card.dataset.start || "0");
      const end = Number(card.dataset.end || start);

      return currentTime >= start && currentTime < end;
    });

    if (active && active !== this.activeSegment) {
      this.focusSegment(active, { seek: false, scroll: true });
    }
  }

  focusSegment(segmentCard, { seek = false, scroll = true } = {}) {
    if (!segmentCard) {
      return;
    }

    if (this.activeSegment) {
      this.activeSegment.classList.remove("active-segment");
      this.activeSegment.removeAttribute("aria-current");
    }

    this.activeSegment = segmentCard;
    this.activeSegment.classList.add("active-segment");
    this.activeSegment.setAttribute("aria-current", "true");

    if (seek) {
      this.audioPlayer.jumpTo(Number(segmentCard.dataset.start || "0"));
    }

    this.waveform.updateActiveSegment(segmentCard);

    const activeElement = document.activeElement;
    const userIsEditing =
      activeElement instanceof HTMLElement &&
      activeElement.matches('[contenteditable="true"]');

    if (!scroll || userIsEditing) {
      return;
    }

    const reduceMotion =
      window.matchMedia &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    this.activeSegment.scrollIntoView({
      behavior: reduceMotion ? "auto" : "smooth",
      block: "center",
    });
  }

  applySearch(query) {
    this.lastSearchQuery = query || "";

    const normalizedQuery = TextUtils.normalizeSpace(query);
    let matches = 0;

    this.getSegments().forEach((card) => {
      const textEl = card.querySelector("[data-role='segment-text']");

      if (!textEl) {
        return;
      }

      const plainText = textEl.textContent || "";

      card.classList.remove("search-match");
      textEl.innerHTML = TextUtils.escapeHtml(plainText);

      if (!normalizedQuery) {
        return;
      }

      const regex = new RegExp(TextUtils.escapeRegExp(normalizedQuery), "gi");
      const segmentMatches = plainText.match(regex);

      if (!segmentMatches) {
        return;
      }

      matches += segmentMatches.length;
      card.classList.add("search-match");

      textEl.innerHTML = TextUtils.escapeHtml(plainText).replace(
        regex,
        (match) => `<mark class="search-hit">${TextUtils.escapeHtml(match)}</mark>`
      );
    });

    if (this.searchCounter) {
      this.searchCounter.textContent = `${matches} ${matches === 1 ? "match" : "matches"}`;
    }
  }

  clearHighlightsForTextElement(textEl, keepCaret = false) {
    const offset = CaretManager.getOffset(textEl);
    const plainText = textEl.textContent || "";

    textEl.innerHTML = TextUtils.escapeHtml(plainText);

    if (keepCaret) {
      CaretManager.setOffset(textEl, offset);
    }
  }

  collectEditedText(options = {}) {
    const includeTimestamps = options.includeTimestamps !== false;
    const includeSpeakers = options.includeSpeakers !== false;

    return this.serialize()
      .map((segment) => this.formatPlainTextSegment(segment, { includeTimestamps, includeSpeakers }))
      .filter(Boolean)
      .join("\n");
  }

  formatPlainTextSegment(segment, { includeTimestamps = true, includeSpeakers = true } = {}) {
    const pieces = [];
    const flags = segment.qualityFlags ? ` [${segment.qualityFlags.replaceAll(",", " ")}]` : "";
    const retry = segment.retryState === "improved" ? " [retry-improved]" : "";

    if (includeTimestamps) {
      pieces.push(`[${TimeFormatter.format(segment.start)} → ${TimeFormatter.format(segment.end)}]${flags}${retry}`);
    }

    if (includeSpeakers && segment.speaker) {
      pieces.push(`${segment.speaker}:`);
    }

    pieces.push(segment.text || "");

    return pieces.join(" ").trim();
  }

  openExportModal() {
    const modal = window.Numen?.modal;

    if (!modal) {
      void this.downloadEditedExport({
        format: "txt",
        includeTimestamps: true,
        includeSpeakers: true,
      });
      return;
    }

    modal.open({
      title: "Export edited transcript",
      description: "The server exports the latest saved transcript revision.",
      confirmLabel: "Export",
      size: "lg",
      content: this.buildExportModalContent(),
      onConfirm: async (overlay) => {
        const format = overlay.querySelector("input[name='exportFormat']:checked")?.value || "txt";
        const includeTimestamps = Boolean(overlay.querySelector("#exportIncludeTimestamps")?.checked);
        const includeSpeakers = Boolean(overlay.querySelector("#exportIncludeSpeakers")?.checked);

        await this.downloadEditedExport({
          format,
          includeTimestamps,
          includeSpeakers,
        });

        window.Numen?.toast?.success(`Exported ${format.toUpperCase()} file.`);
      },
    });
  }

  buildExportModalContent() {
    const wrapper = document.createElement("div");

    wrapper.className = "export-modal-content";
    wrapper.innerHTML = `
      <div class="export-format-grid" role="radiogroup" aria-label="Export format">
        <label class="format-card">
          <input type="radio" name="exportFormat" value="txt" checked>
          <span>
            <strong>TXT</strong>
            <small>Readable transcript for notes</small>
          </span>
        </label>

        <label class="format-card">
          <input type="radio" name="exportFormat" value="srt">
          <span>
            <strong>SRT</strong>
            <small>Subtitle format with cue numbers</small>
          </span>
        </label>

        <label class="format-card">
          <input type="radio" name="exportFormat" value="vtt">
          <span>
            <strong>VTT</strong>
            <small>Web captions and browser players</small>
          </span>
        </label>

        <label class="format-card">
          <input type="radio" name="exportFormat" value="json">
          <span>
            <strong>JSON</strong>
            <small>Canonical saved document and metadata</small>
          </span>
        </label>
      </div>

      <div class="export-switches">
        <label class="switch-option">
          <input id="exportIncludeTimestamps" type="checkbox" checked>
          <span>Include timestamps</span>
        </label>

        <label class="switch-option">
          <input id="exportIncludeSpeakers" type="checkbox" checked>
          <span>Include speaker names</span>
        </label>
      </div>
    `;

    return wrapper;
  }

  async downloadEditedExport({ format = "txt", includeTimestamps = true, includeSpeakers = true } = {}) {
    const normalizedFormat = String(format || "txt").toLowerCase();
    const allowedFormats = new Set(["txt", "srt", "vtt", "json"]);
    const selectedFormat = allowedFormats.has(normalizedFormat) ? normalizedFormat : "txt";
    if (!this.workspace) {
      throw new Error("Server transcript workspace is unavailable.");
    }
    await this.workspace.prepareExport(
      selectedFormat,
      includeTimestamps,
      includeSpeakers
    );
  }

  buildSrtExport({ includeSpeakers = true } = {}) {
    return this.serialize()
      .map((segment, index) => {
        const text = this.formatSubtitleText(segment, { includeSpeakers });

        return [
          String(index + 1),
          `${this.formatSrtTime(segment.start)} --> ${this.formatSrtTime(segment.end)}`,
          text,
        ].join("\n");
      })
      .join("\n\n");
  }

  buildVttExport({ includeSpeakers = true } = {}) {
    const cues = this.serialize()
      .map((segment) => {
        const text = this.formatSubtitleText(segment, { includeSpeakers });

        return [
          `${this.formatVttTime(segment.start)} --> ${this.formatVttTime(segment.end)}`,
          text,
        ].join("\n");
      })
      .join("\n\n");

    return `WEBVTT\n\n${cues}`;
  }

  formatSubtitleText(segment, { includeSpeakers = true } = {}) {
    const text = TextUtils.normalizeSpace(segment.text || "");

    if (includeSpeakers && segment.speaker) {
      return `${segment.speaker}: ${text}`;
    }

    return text;
  }

  formatSrtTime(seconds) {
    return this.formatSubtitleTime(seconds, ",");
  }

  formatVttTime(seconds) {
    return this.formatSubtitleTime(seconds, ".");
  }

  formatSubtitleTime(seconds, millisecondSeparator) {
    const safeSeconds = Math.max(0, Number(seconds) || 0);
    const hours = Math.floor(safeSeconds / 3600);
    const minutes = Math.floor((safeSeconds % 3600) / 60);
    const secs = Math.floor(safeSeconds % 60);
    const millis = Math.round((safeSeconds - Math.floor(safeSeconds)) * 1000);

    return [
      String(hours).padStart(2, "0"),
      String(minutes).padStart(2, "0"),
      String(secs).padStart(2, "0"),
    ].join(":") + `${millisecondSeparator}${String(millis).padStart(3, "0")}`;
  }

  async copyEditedText() {
    await navigator.clipboard.writeText(this.collectEditedText());

    if (!this.copyButton) {
      return;
    }

    const originalLabel = this.copyButton.textContent;

    this.copyButton.textContent = "Copied";

    window.setTimeout(() => {
      this.copyButton.textContent = originalLabel || "Copy text";
    }, 1200);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  new TranscriptEditor();
});
