"use strict";

/**
 * Numen Script Transcript Editor
 *
 * Architecture:
 * - AudioPlayer: isolated audio playback and timeline logic.
 * - HistoryManager: undo / redo snapshots.
 * - SpeakerManager: inline speaker renaming.
 * - TranscriptEditor: segment editing, search, export, keyboard UX.
 *
 * The progress UI is intentionally separated from audio logic.
 * Later, WaveSurfer.js can replace the timeline view without rewriting
 * TranscriptEditor or segment synchronization.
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
  constructor({ maxSize = 80 } = {}) {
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

    if (last && JSON.stringify(last) === JSON.stringify(snapshot)) {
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

  redo(currentSnapshot) {
    if (this.redoStack.length === 0) {
      return null;
    }

    const next = this.redoStack.pop();

    if (currentSnapshot) {
      this.undoStack.push(next);
    }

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
}

class AudioPlayer {
  constructor() {
    this.audio = document.getElementById("transcriptAudio");
    this.playButton = document.getElementById("editorPlayButton");
    this.playIcon = document.getElementById("editorPlayIcon");
    this.currentTimeLabel = document.getElementById("editorCurrentTime");
    this.durationLabel = document.getElementById("editorDuration");
    this.progressTrack = document.getElementById("editorProgressTrack");
    this.progressFill = document.getElementById("editorProgressFill");
    this.progressHandle = document.getElementById("editorProgressHandle");
    this.statusLabel = document.getElementById("editorPlayerStatus");

    this.timeUpdateCallbacks = [];
    this.ready = false;

    this.bindEvents();
  }

  bindEvents() {
    if (!this.audio) {
      return;
    }

    this.playButton?.addEventListener("click", () => {
      this.toggle();
    });

    this.audio.addEventListener("loadedmetadata", () => {
      this.ready = true;
      this.updateUi();

      if (this.statusLabel) {
        this.statusLabel.textContent = "Audio loaded. Click any segment to navigate.";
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
      this.ready = false;
      this.disablePlayer("Audio source is not available yet. Add a /media/{job_id} route to enable playback.");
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

  emitTimeUpdate() {
    const currentTime = this.getCurrentTime();

    this.timeUpdateCallbacks.forEach((callback) => {
      callback(currentTime);
    });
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

    this.audio.currentTime = Math.max(0, seconds);
    this.updateUi();

    if (shouldPlay) {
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

    this.audio.currentTime = ratio * this.audio.duration;
    this.updateUi();
  }

  getCurrentTime() {
    return this.audio ? this.audio.currentTime : 0;
  }

  updateUi() {
    if (!this.audio) {
      return;
    }

    const current = this.audio.currentTime || 0;
    const duration = Number.isFinite(this.audio.duration) ? this.audio.duration : 0;
    const progress = duration > 0 ? (current / duration) * 100 : 0;

    if (this.currentTimeLabel) {
      this.currentTimeLabel.textContent = TimeFormatter.format(current);
    }

    if (this.durationLabel) {
      this.durationLabel.textContent = TimeFormatter.format(duration);
    }

    if (this.progressFill) {
      this.progressFill.style.width = `${progress}%`;
    }

    if (this.progressHandle) {
      this.progressHandle.style.left = `${progress}%`;
    }

    if (this.progressTrack) {
      this.progressTrack.setAttribute("aria-valuenow", String(Math.round(progress)));
    }
  }

  updatePlayState(isPlaying) {
    if (this.playIcon) {
      this.playIcon.textContent = isPlaying ? "Ⅱ" : "▶";
    }

    this.playButton?.classList.toggle("is-playing", isPlaying);
  }

  disablePlayer(message) {
    if (this.statusLabel) {
      this.statusLabel.textContent = message;
    }

    this.playButton?.setAttribute("disabled", "disabled");
    this.progressTrack?.setAttribute("aria-disabled", "true");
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
    this.saveButton?.addEventListener("click", () => {
      this.save(false);
    });

    this.applyAllButton?.addEventListener("click", () => {
      this.save(true);
    });

    this.cancelButton?.addEventListener("click", () => {
      this.close();
    });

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
    this.originalSpeaker = segmentCard.dataset.speaker || "Speaker";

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

    this.editor.captureHistory();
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

class TranscriptEditor {
  constructor() {
    this.root = document.getElementById("transcriptEditor");
    this.segmentsContainer = document.getElementById("segments");
    this.searchInput = document.getElementById("transcriptSearch");
    this.searchCounter = document.getElementById("searchCounter");
    this.downloadButton = document.getElementById("downloadEdited");
    this.copyButton = document.getElementById("copyEdited");

    this.audioPlayer = new AudioPlayer();
    this.history = new HistoryManager();
    this.speakerManager = new SpeakerManager(this);

    this.activeSegment = null;
    this.inputHistoryTimer = null;
    this.lastSearchQuery = "";

    if (!this.root || !this.segmentsContainer) {
      return;
    }

    this.bindEvents();
    this.history.capture(this.serialize());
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
      }
    });

    this.segmentsContainer.addEventListener("focusin", (event) => {
      const textEl = event.target.closest("[data-role='segment-text']");

      if (textEl) {
        this.clearHighlightsForTextElement(textEl);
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
      this.downloadEditedText();
    });

    this.copyButton?.addEventListener("click", async () => {
      await this.copyEditedText();
    });

    document.addEventListener("keydown", (event) => {
      this.handleGlobalKeydown(event);
    });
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
      const start = Number(segmentCard.dataset.start || "0");

      this.setActiveSegment(segmentCard);
      this.audioPlayer.jumpTo(start);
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
    return [...this.segmentsContainer.querySelectorAll(".segment-card")].map((card, index) => {
      const textEl = card.querySelector("[data-role='segment-text']");
      const speaker = card.dataset.speaker || "Speaker";

      return {
        index,
        start: Number(card.dataset.start || "0"),
        end: Number(card.dataset.end || card.dataset.start || "0"),
        speaker,
        originalSpeaker: card.dataset.originalSpeaker || speaker,
        text: TextUtils.normalizeSpace(textEl?.textContent || ""),
        flags: card.dataset.flags || "",
      };
    });
  }

  restore(snapshot) {
    this.history.restore(() => {
      this.segmentsContainer.innerHTML = snapshot
        .map((segment, index) => this.createSegmentHtml(segment, index))
        .join("");

      this.activeSegment = null;
      this.applySearch(this.lastSearchQuery);
    });
  }

  createSegmentHtml(segment, index) {
    const start = Number(segment.start || 0);
    const end = Number(segment.end || start);
    const speaker = segment.speaker || "Speaker";
    const text = segment.text || "";

    return `
      <article
        class="segment-card transcript-segment"
        data-segment-index="${index}"
        data-start="${start}"
        data-end="${end}"
        data-speaker="${TextUtils.escapeHtml(speaker)}"
        data-original-speaker="${TextUtils.escapeHtml(segment.originalSpeaker || speaker)}">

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
        </div>

        <div
          class="segment-text"
          data-role="segment-text"
          contenteditable="true"
          spellcheck="true">${TextUtils.escapeHtml(text)}</div>
      </article>
    `;
  }

  captureHistory() {
    this.history.capture(this.serialize());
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
    }
  }

  redo() {
    const snapshot = this.history.redo(this.serialize());

    if (snapshot) {
      this.restore(snapshot);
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

    const speaker = segmentCard.dataset.speaker || "Speaker";
    const originalSpeaker = segmentCard.dataset.originalSpeaker || speaker;

    textEl.textContent = before;
    segmentCard.dataset.end = String(splitTime);

    const timeChip = segmentCard.querySelector("[data-role='seek']");
    if (timeChip) {
      timeChip.textContent = `${start.toFixed(2)}s → ${splitTime.toFixed(2)}s`;
    }

    const newSegment = {
      start: splitTime,
      end,
      speaker,
      originalSpeaker,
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
    this.captureHistory();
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

    const previousText = TextUtils.normalizeSpace(previousTextEl.textContent || "");
    const currentText = TextUtils.normalizeSpace(currentTextEl.textContent || "");
    const mergedText = TextUtils.normalizeSpace(`${previousText} ${currentText}`);

    previousTextEl.textContent = mergedText;
    previous.dataset.end = segmentCard.dataset.end || previous.dataset.end;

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
    this.captureHistory();
  }

  getSegmentIndex(segmentCard) {
    return [...this.segmentsContainer.querySelectorAll(".segment-card")].indexOf(segmentCard);
  }

  renumberSegments() {
    [...this.segmentsContainer.querySelectorAll(".segment-card")].forEach((card, index) => {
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
    [...this.segmentsContainer.querySelectorAll(".segment-card")].forEach((card) => {
      if ((card.dataset.speaker || "Speaker") === oldName) {
        this.renameSpeaker(card, nextName);
      }
    });
  }

  syncActiveSegment(currentTime) {
    const segments = [...this.segmentsContainer.querySelectorAll(".segment-card")];

    const active = segments.find((card) => {
      const start = Number(card.dataset.start || "0");
      const end = Number(card.dataset.end || start);

      return currentTime >= start && currentTime < end;
    });

    if (active && active !== this.activeSegment) {
      this.setActiveSegment(active, true);
    }
  }

  setActiveSegment(segmentCard, shouldScroll = false) {
    if (this.activeSegment) {
      this.activeSegment.classList.remove("active-segment");
    }

    this.activeSegment = segmentCard;
    this.activeSegment.classList.add("active-segment");

    if (shouldScroll) {
      this.activeSegment.scrollIntoView({
        behavior: "smooth",
        block: "center",
      });
    }
  }

  applySearch(query) {
    this.lastSearchQuery = query || "";

    const normalizedQuery = TextUtils.normalizeSpace(query);

    let matches = 0;

    [...this.segmentsContainer.querySelectorAll(".segment-card")].forEach((card) => {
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

  clearHighlightsForTextElement(textEl) {
    const plainText = textEl.textContent || "";

    textEl.innerHTML = TextUtils.escapeHtml(plainText);
    CaretManager.setOffset(textEl, plainText.length);
  }

  collectEditedText() {
    return this.serialize()
      .map((segment) => {
        const speaker = segment.speaker && segment.speaker !== "Speaker"
          ? `${segment.speaker}: `
          : "";

        return `${speaker}${segment.text}`;
      })
      .filter(Boolean)
      .join("\n");
  }

  downloadEditedText() {
    const blob = new Blob(
      [this.collectEditedText() + "\n"],
      {
        type: "text/plain;charset=utf-8",
      }
    );

    const link = document.createElement("a");

    link.href = URL.createObjectURL(blob);
    link.download = "edited_transcript.txt";
    link.click();

    URL.revokeObjectURL(link.href);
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