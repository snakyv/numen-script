"use strict";

/**
 * UploadManager controls the async upload flow.
 *
 * It keeps the HTML form useful without JavaScript while improving the modern
 * fetch path with drag-and-drop feedback, client-side file validation, toasts,
 * and an immediate redirect to the queued job page after HTTP 202.
 */
class UploadManager {
  constructor() {
    this.form = document.getElementById("uploadForm") || document.querySelector("form.upload-layout");
    this.dropzone = document.getElementById("dropzone");
    this.fileInput = document.getElementById("fileInput");
    this.fileName = document.getElementById("fileName");
    this.fileState = document.getElementById("fileState");
    this.feedback = document.getElementById("uploadFeedback");
    this.submitButton = document.getElementById("uploadSubmit") || this.form?.querySelector('button[type="submit"]');

    if (!this.form) {
      return;
    }

    this.bindDropzone();
    this.bindSubmit();
  }

  bindDropzone() {
    if (!this.dropzone || !this.fileInput) {
      return;
    }

    ["dragenter", "dragover"].forEach((eventName) => {
      this.dropzone.addEventListener(eventName, (event) => {
        event.preventDefault();
        this.dropzone.classList.add("dragover");
      });
    });

    ["dragleave", "drop"].forEach((eventName) => {
      this.dropzone.addEventListener(eventName, (event) => {
        event.preventDefault();
        this.dropzone.classList.remove("dragover");
      });
    });

    this.dropzone.addEventListener("drop", (event) => {
      const files = event.dataTransfer?.files || [];

      if (files.length) {
        this.fileInput.files = files;
        this.updateFileLabel(files[0]);
        this.setFeedback("File ready. Review settings and start transcription.", "success");
      }
    });

    this.fileInput.addEventListener("change", () => {
      const file = this.getSelectedFile();

      if (file) {
        this.updateFileLabel(file);
        this.setFeedback("File ready. Review settings and start transcription.", "success");
      }
    });
  }

  bindSubmit() {
    this.form.addEventListener("submit", async (event) => {
      if (!window.fetch || !window.FormData) {
        return;
      }

      event.preventDefault();

      try {
        const file = this.validateSelectedFile();

        this.clearInlineError();
        this.setSubmitting(true);
        this.setFeedback(`Uploading ${file.name} and creating a queued job...`, "info");

        const response = await fetch(this.form.action, {
          method: "POST",
          body: new FormData(this.form),
          headers: {
            Accept: "application/json",
          },
          cache: "no-store",
        });

        const payload = await this.parseResponsePayload(response);

        if (!response.ok) {
          const publicMessage =
            typeof payload.error === "string"
              ? payload.error
              : payload.error?.message;
          throw new Error(publicMessage || `Upload failed with HTTP ${response.status}`);
        }

        const targetUrl = this.resolveJobUrl(payload, response);

        window.Numen?.toast?.success("Job queued. Opening progress page...");
        window.location.assign(targetUrl);
      } catch (error) {
        this.setSubmitting(false);
        this.setFeedback(error.message || "Upload failed.", "error");
        window.Numen?.toast?.error(error.message || "Upload failed.");
      }
    });
  }

  getSelectedFile() {
    if (!this.fileInput || !this.fileInput.files || this.fileInput.files.length === 0) {
      return null;
    }

    return this.fileInput.files[0];
  }

  validateSelectedFile() {
    const file = this.getSelectedFile();

    if (!file) {
      throw new Error("Choose an audio or video file first.");
    }

    const maxBytes = Number(this.form.dataset.maxUploadBytes || "0");

    if (maxBytes > 0 && file.size > maxBytes) {
      const label = this.form.dataset.maxUploadLabel || this.formatBytes(maxBytes);

      throw new Error(`File is too large. Maximum allowed size is ${label}.`);
    }

    return file;
  }

  updateFileLabel(file) {
    if (!this.fileName || !file) {
      return;
    }

    this.fileName.textContent = `${file.name} · ${this.formatBytes(file.size)}`;
    this.dropzone?.classList.add("is-selected");

    if (this.fileState) {
      this.fileState.textContent = "Ready to transcribe";
    }
  }

  formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) {
      return "0 MB";
    }

    const gib = bytes / 1024 / 1024 / 1024;

    if (gib >= 1) {
      return `${gib.toFixed(2)} GB`;
    }

    return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
  }

  setSubmitting(isSubmitting) {
    if (!this.submitButton) {
      return;
    }

    this.submitButton.disabled = isSubmitting;
    this.submitButton.setAttribute("aria-busy", isSubmitting ? "true" : "false");
    this.submitButton.textContent = isSubmitting ? "Creating queued job..." : "Start transcription";
    this.form?.setAttribute("aria-busy", isSubmitting ? "true" : "false");
    this.dropzone?.classList.toggle("is-uploading", isSubmitting);
  }

  setFeedback(message, kind = "info") {
    if (!this.feedback) {
      return;
    }

    this.feedback.textContent = message || "";
    this.feedback.className = `upload-feedback upload-feedback-${kind}`;

    if (message) {
      this.feedback.classList.add("is-visible");
    } else {
      this.feedback.classList.remove("is-visible");
    }
  }

  clearInlineError() {
    const alert = document.querySelector(".alert.alert-error");

    if (alert) {
      alert.remove();
    }
  }

  async parseResponsePayload(response) {
    const contentType = response.headers.get("content-type") || "";

    if (contentType.includes("application/json")) {
      return response.json().catch(() => ({}));
    }

    const text = await response.text().catch(() => "");

    return { text };
  }

  resolveJobUrl(payload, response) {
    if (payload?.job_url) {
      return payload.job_url;
    }

    if (payload?.status_url) {
      return payload.status_url.replace("/api/jobs/", "/jobs/");
    }

    if (response.redirected && response.url) {
      return response.url;
    }

    throw new Error("Server accepted the upload but did not return a job URL.");
  }
}

document.addEventListener("DOMContentLoaded", () => {
  new UploadManager();
});
