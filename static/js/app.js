"use strict";

/**
 * Global UI runtime for Numen Script.
 *
 * Framework-free shared layer:
 * - ToastManager: floating notifications.
 * - ModalManager: accessible confirmation/custom dialogs.
 * - DashboardController: robust dashboard context menu actions.
 * - AppController: global bootstrapping and shared bindings.
 */

class ToastManager {
  constructor({ containerId = "toastViewport", defaultDuration = 4200 } = {}) {
    this.containerId = containerId;
    this.defaultDuration = defaultDuration;
    this.container = this.ensureContainer();
  }

  ensureContainer() {
    let container = document.getElementById(this.containerId);

    if (!container) {
      container = document.createElement("div");
      container.id = this.containerId;
      container.className = "toast-viewport";
      container.setAttribute("aria-live", "polite");
      container.setAttribute("aria-atomic", "false");
      document.body.appendChild(container);
    }

    return container;
  }

  show({ type = "info", title = "", message = "", duration = this.defaultDuration } = {}) {
    const safeType = ["success", "error", "info", "warning"].includes(type) ? type : "info";

    const toast = document.createElement("article");
    toast.className = `toast toast-${safeType}`;
    toast.setAttribute("role", safeType === "error" ? "alert" : "status");

    const icon = document.createElement("span");
    icon.className = "toast-icon";
    icon.textContent = {
      success: "✓",
      error: "!",
      warning: "!",
      info: "i",
    }[safeType];

    const body = document.createElement("div");
    body.className = "toast-body";

    const heading = document.createElement("strong");
    heading.textContent = title || {
      success: "Done",
      error: "Something went wrong",
      warning: "Check this",
      info: "Notice",
    }[safeType];

    const text = document.createElement("p");
    text.textContent = message || "";

    body.append(heading, text);

    const close = document.createElement("button");
    close.type = "button";
    close.className = "toast-close";
    close.setAttribute("aria-label", "Dismiss notification");
    close.textContent = "×";

    const progress = document.createElement("span");
    progress.className = "toast-progress";
    progress.style.animationDuration = `${duration}ms`;

    toast.append(icon, body, close, progress);
    this.container.appendChild(toast);

    requestAnimationFrame(() => {
      toast.classList.add("is-visible");
    });

    const timer = window.setTimeout(() => {
      this.dismiss(toast);
    }, duration);

    close.addEventListener("click", () => {
      window.clearTimeout(timer);
      this.dismiss(toast);
    });

    return toast;
  }

  success(message, title = "Done") {
    return this.show({ type: "success", title, message });
  }

  error(message, title = "Error") {
    return this.show({ type: "error", title, message, duration: 5600 });
  }

  info(message, title = "Info") {
    return this.show({ type: "info", title, message });
  }

  warning(message, title = "Warning") {
    return this.show({ type: "warning", title, message, duration: 5200 });
  }

  dismiss(toast) {
    if (!toast || toast.classList.contains("is-leaving")) {
      return;
    }

    toast.classList.add("is-leaving");

    window.setTimeout(() => {
      toast.remove();
    }, 240);
  }
}

class ModalManager {
  constructor({ rootId = "modalRoot" } = {}) {
    this.rootId = rootId;
    this.root = this.ensureRoot();
    this.activeModal = null;
    this.previousFocus = null;

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && this.activeModal) {
        this.close();
      }
    });
  }

  ensureRoot() {
    let root = document.getElementById(this.rootId);

    if (!root) {
      root = document.createElement("div");
      root.id = this.rootId;
      root.className = "modal-root";
      document.body.appendChild(root);
    }

    return root;
  }

  open({
    title = "Confirm action",
    description = "",
    content = "",
    confirmLabel = "Confirm",
    cancelLabel = "Cancel",
    danger = false,
    size = "md",
    onConfirm = null,
    onCancel = null,
  } = {}) {
    this.close();

    this.previousFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;

    const overlay = document.createElement("div");
    overlay.className = "modal-overlay";
    overlay.dataset.modalOverlay = "true";

    const dialog = document.createElement("section");
    dialog.className = `modal-dialog modal-${size}`;
    dialog.setAttribute("role", "dialog");
    dialog.setAttribute("aria-modal", "true");
    dialog.setAttribute("aria-labelledby", "modalTitle");

    const header = document.createElement("header");
    header.className = "modal-header";

    const titleElement = document.createElement("h2");
    titleElement.id = "modalTitle";
    titleElement.textContent = title;

    const closeButton = document.createElement("button");
    closeButton.type = "button";
    closeButton.className = "modal-close";
    closeButton.setAttribute("aria-label", "Close modal");
    closeButton.textContent = "×";

    header.append(titleElement, closeButton);

    const body = document.createElement("div");
    body.className = "modal-body";

    if (description) {
      const paragraph = document.createElement("p");
      paragraph.className = "modal-description";
      paragraph.textContent = description;
      body.appendChild(paragraph);
    }

    if (content instanceof HTMLElement) {
      body.appendChild(content);
    } else if (content) {
      const wrapper = document.createElement("div");
      wrapper.innerHTML = String(content);
      body.appendChild(wrapper);
    }

    const footer = document.createElement("footer");
    footer.className = "modal-footer";

    const cancelButton = document.createElement("button");
    cancelButton.type = "button";
    cancelButton.className = "button";
    cancelButton.textContent = cancelLabel;

    const confirmButton = document.createElement("button");
    confirmButton.type = "button";
    confirmButton.className = danger ? "button button-danger" : "button button-primary";
    confirmButton.textContent = confirmLabel;

    footer.append(cancelButton, confirmButton);
    dialog.append(header, body, footer);
    overlay.appendChild(dialog);
    this.root.appendChild(overlay);
    this.activeModal = overlay;

    const closeWithCancel = () => {
      if (typeof onCancel === "function") {
        onCancel(overlay);
      }

      this.close();
    };

    overlay.addEventListener("click", (event) => {
      if (event.target === overlay) {
        closeWithCancel();
      }
    });

    closeButton.addEventListener("click", closeWithCancel);
    cancelButton.addEventListener("click", closeWithCancel);

    confirmButton.addEventListener("click", async () => {
      confirmButton.disabled = true;
      confirmButton.setAttribute("aria-busy", "true");

      try {
        if (typeof onConfirm === "function") {
          const shouldClose = await onConfirm(overlay);

          if (shouldClose === false) {
            confirmButton.disabled = false;
            confirmButton.removeAttribute("aria-busy");
            return;
          }
        }

        this.close();
      } catch (error) {
        confirmButton.disabled = false;
        confirmButton.removeAttribute("aria-busy");
        window.Numen?.toast?.error(error.message || "The action could not be completed.");
      }
    });

    requestAnimationFrame(() => {
      overlay.classList.add("is-visible");
      const firstFocusable = dialog.querySelector("input, select, textarea, button, a[href]");
      (firstFocusable || confirmButton).focus();
    });

    return overlay;
  }

  confirm({ title, description, confirmLabel = "Confirm", danger = false, onConfirm }) {
    return this.open({
      title,
      description,
      confirmLabel,
      danger,
      onConfirm,
    });
  }

  close() {
    if (!this.activeModal) {
      return;
    }

    const modal = this.activeModal;

    modal.classList.add("is-leaving");

    window.setTimeout(() => {
      modal.remove();

      if (this.activeModal === modal) {
        this.activeModal = null;
      }

      if (this.previousFocus) {
        this.previousFocus.focus();
        this.previousFocus = null;
      }
    }, 180);
  }
}

/**
 * DashboardController owns the whole dashboard action flow.
 *
 * The previous implementation used a custom bubbling event from ContextMenuManager
 * and then searched the row again with CSS.escape(...). That made the action path
 * fragile in browsers/environments where CSS.escape is missing or when the menu
 * is rendered differently. This version handles the click directly from the
 * dashboard root and always resolves the row via closest("[data-job-row]").
 */
class DashboardController {
  constructor() {
    this.root = document.querySelector("[data-dashboard]");
    this.activeMenu = null;
    this.activeTrigger = null;
    this.activeWrap = null;
    this.activeRow = null;

    if (!this.root) {
      return;
    }

    this.bindEvents();
  }

  /**
   * Convert any EventTarget to a safe Element.
   * Some browsers can report a text node as the click target, and text nodes do
   * not implement closest(...). Guarding this keeps the whole UI runtime alive.
   */
  getTargetElement(event) {
    const target = event.target;

    if (target instanceof Element) {
      return target;
    }

    if (target instanceof Node && target.parentElement) {
      return target.parentElement;
    }

    return null;
  }

  bindEvents() {
    this.root.addEventListener("click", (event) => {
      const target = this.getTargetElement(event);

      if (!target) {
        return;
      }

      const trigger = target.closest("[data-context-trigger]");

      if (trigger && this.root.contains(trigger)) {
        event.preventDefault();
        event.stopPropagation();
        this.toggleMenu(trigger);
        return;
      }

      const actionButton = target.closest("[data-context-action]");

      if (actionButton && this.root.contains(actionButton)) {
        event.preventDefault();
        event.stopPropagation();

        const row = actionButton.closest("[data-job-row]");
        const action = actionButton.dataset.contextAction || "";

        this.closeMenu();
        this.handleAction(action, row);
      }
    });

    document.addEventListener("click", (event) => {
      if (!this.activeMenu) {
        return;
      }

      const target = this.getTargetElement(event);

      if (!target || !target.closest("[data-context-menu-wrap]")) {
        this.closeMenu();
      }
    });

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        this.closeMenu();
      }
    });
  }

  toggleMenu(trigger) {
    const wrap = trigger.closest("[data-context-menu-wrap]");
    const row = trigger.closest("[data-job-row]");
    const menu = wrap?.querySelector("[data-context-menu], .context-menu");

    if (!wrap || !menu) {
      window.Numen?.toast?.warning("The action menu markup is incomplete.");
      return;
    }

    if (this.activeMenu === menu && !menu.classList.contains("hidden")) {
      this.closeMenu();
      return;
    }

    this.closeMenu();

    menu.classList.remove("hidden");
    wrap.classList.add("is-open");
    row?.classList.add("is-menu-open");
    trigger.setAttribute("aria-expanded", "true");

    this.activeMenu = menu;
    this.activeTrigger = trigger;
    this.activeWrap = wrap;
    this.activeRow = row || null;

    this.keepMenuInViewport(menu);
  }

  keepMenuInViewport(menu) {
    window.requestAnimationFrame(() => {
      const rect = menu.getBoundingClientRect();
      const viewportPadding = 16;

      menu.classList.toggle("align-left", rect.right > window.innerWidth - viewportPadding);
      menu.classList.toggle("drop-up", rect.bottom > window.innerHeight - viewportPadding);
    });
  }

  closeMenu() {
    if (this.activeMenu) {
      this.activeMenu.classList.add("hidden");
      this.activeMenu.classList.remove("align-left", "drop-up");
    }

    if (this.activeTrigger) {
      this.activeTrigger.setAttribute("aria-expanded", "false");
    }

    if (this.activeWrap) {
      this.activeWrap.classList.remove("is-open");
    }

    if (this.activeRow) {
      this.activeRow.classList.remove("is-menu-open");
    }

    this.activeMenu = null;
    this.activeTrigger = null;
    this.activeWrap = null;
    this.activeRow = null;
  }

  handleAction(action, row) {
    if (!row) {
      window.Numen?.toast?.error("Could not resolve the selected job row.");
      return;
    }

    const jobId = row.dataset.jobId || "";
    const filename = row.dataset.filename || row.querySelector("[data-job-title]")?.textContent?.trim() || jobId;

    if (!jobId) {
      window.Numen?.toast?.error("This job row is missing a job id.");
      return;
    }

    try {
      if (action === "open") {
        this.openJob(row, jobId);
        return;
      }

      if (action === "rename") {
        this.renameJob(row, jobId, filename);
        return;
      }

      if (action === "delete") {
        this.deleteJob(row, jobId, filename);
        return;
      }

      window.Numen?.toast?.warning(`Unknown action: ${action || "empty"}`);
    } catch (error) {
      window.Numen?.toast?.error(error.message || "Dashboard action failed.");
    }
  }

  openJob(row, jobId) {
    const targetUrl = row.dataset.jobOpenUrl || `/jobs/${encodeURIComponent(jobId)}`;
    window.location.assign(targetUrl);
  }

  renameJob(row, jobId, filename) {
    const input = document.createElement("input");
    input.type = "text";
    input.value = filename || "";
    input.className = "modal-input";
    input.setAttribute("aria-label", "New job name");

    window.Numen.modal.open({
      title: "Rename transcription",
      description: "Give this job a clearer name for your local workspace.",
      content: input,
      confirmLabel: "Save name",
      onConfirm: async () => {
        const nextName = input.value.trim();

        if (!nextName) {
          throw new Error("Name cannot be empty.");
        }

        const updateUrl = row.dataset.jobUpdateUrl || `/api/jobs/${encodeURIComponent(jobId)}`;
        const response = await fetch(updateUrl, {
          method: "PATCH",
          headers: {
            "Content-Type": "application/json",
            Accept: "application/json",
          },
          body: JSON.stringify({ original_filename: nextName }),
        });

        const payload = await this.parseJsonResponse(response);

        if (!response.ok) {
          throw new Error(payload.error || `Rename failed with HTTP ${response.status}`);
        }

        row.dataset.filename = nextName;

        const title = row.querySelector("[data-job-title]");

        if (title) {
          title.textContent = nextName;
        }

        window.Numen.toast.success("Job name updated.");
      },
    });
  }

  deleteJob(row, jobId, filename) {
    window.Numen.modal.confirm({
      title: "Delete transcription?",
      description: `Are you sure you want to delete "${filename || jobId}"? This removes the job from your dashboard.`,
      confirmLabel: "Delete",
      danger: true,
      onConfirm: async () => {
        const deleteUrl = row.dataset.jobDeleteUrl || `/api/jobs/${encodeURIComponent(jobId)}`;
        const response = await fetch(deleteUrl, {
          method: "DELETE",
          headers: {
            Accept: "application/json",
          },
          cache: "no-store",
        });

        const payload = await this.parseJsonResponse(response);

        if (!response.ok) {
          throw new Error(payload.error || `Delete failed with HTTP ${response.status}`);
        }

        row.classList.add("is-removing");

        window.setTimeout(() => {
          row.remove();
          this.updateStatsAfterDelete();
        }, 240);

        window.Numen.toast.success("Transcription removed from dashboard.");
      },
    });
  }

  async parseJsonResponse(response) {
    const contentType = response.headers.get("content-type") || "";

    if (contentType.includes("application/json")) {
      return response.json().catch(() => ({}));
    }

    const text = await response.text().catch(() => "");

    return { text };
  }

  updateStatsAfterDelete() {
    const totalJobs = this.root.querySelectorAll("[data-job-row]").length;

    if (totalJobs === 0) {
      window.location.reload();
    }
  }
}

class RuntimeStatusController {
  constructor({ intervalMs = 15000 } = {}) {
    this.root = document.querySelector("[data-runtime-status]");
    this.intervalMs = intervalMs;
    this.timer = null;

    if (!this.root || !window.fetch) {
      return;
    }

    this.refresh();
    this.timer = window.setInterval(() => {
      if (!document.hidden) {
        this.refresh();
      }
    }, this.intervalMs);
  }

  async refresh() {
    try {
      const response = await fetch(this.root.dataset.runtimeUrl || "/api/runtime", {
        headers: { Accept: "application/json" },
        cache: "no-store",
      });
      const payload = await response.json();
      this.render(this.hint(payload));
    } catch (_error) {
      this.render({
        state: "unknown",
        title: "Runtime status unavailable",
        message: "The status endpoint could not be reached.",
      });
    }
  }

  hint(payload) {
    const status = String(payload?.status || "unknown");
    const modelState = String(payload?.model?.state || "empty");

    if (status === "preparing" || modelState === "loading") {
      return {
        state: "preparing",
        title: "Preparing transcription model",
        message: "The server remains responsive while model preparation runs.",
      };
    }
    if (status === "unavailable") {
      if (payload?.strict && modelState === "empty") {
        return {
          state: "unavailable",
          title: "Strict runtime is waiting for a model",
          message: "Restart the server with --preload-model and a deterministic profile or model.",
        };
      }
      const failed = Array.isArray(payload?.checks)
        ? payload.checks.find((check) => check?.status === "failed")
        : null;
      return {
        state: "unavailable",
        title: "Transcription runtime unavailable",
        message:
          failed?.message ||
          payload?.model?.last_error_message ||
          "Run python main.py doctor for diagnostics.",
      };
    }
    if (modelState === "ready") {
      return {
        state: "ready",
        title: "Transcription runtime ready",
        message: "The ASR model is loaded in the process cache.",
      };
    }
    if (status === "disabled") {
      return {
        state: "disabled",
        title: "Runtime preflight disabled",
        message: "Model capability will be verified only when a job starts.",
      };
    }
    if (["available", "degraded"].includes(status)) {
      return {
        state: status,
        title: "Transcription dependencies ready",
        message: "The model will be loaded when the first matching job starts.",
      };
    }
    return {
      state: "unknown",
      title: "Checking transcription runtime",
      message: "Runtime capability information is not available yet.",
    };
  }

  render({ state, title, message }) {
    if (!this.root) {
      return;
    }

    ["ready", "available", "preparing", "degraded", "unavailable", "disabled", "unknown"]
      .forEach((value) => this.root.classList.remove(`runtime-${value}`));
    this.root.classList.add(`runtime-${state}`);

    const titleElement = this.root.querySelector("[data-runtime-title]");
    const messageElement = this.root.querySelector("[data-runtime-message]");
    if (titleElement) {
      titleElement.textContent = title;
    }
    if (messageElement) {
      messageElement.textContent = message;
    }
  }
}

class AppController {
  constructor() {
    window.Numen = window.Numen || {};
    window.Numen.toast = new ToastManager();
    window.Numen.modal = new ModalManager();

    this.dashboard = new DashboardController();
    this.runtimeStatus = new RuntimeStatusController();

    this.bindCopyButtons();
    this.bindReducedMotion();
    this.bindNavigationState();
  }

  bindCopyButtons() {
    document.addEventListener("click", async (event) => {
      const target = event.target instanceof Element
        ? event.target
        : event.target instanceof Node
          ? event.target.parentElement
          : null;

      const copyButton = target?.closest("[data-copy]");

      if (!copyButton) {
        return;
      }

      try {
        await navigator.clipboard.writeText(copyButton.dataset.copy || "");
        window.Numen.toast.success("Copied to clipboard.");
      } catch (_error) {
        window.Numen.toast.error("Clipboard access was blocked by the browser.");
      }
    });
  }

  bindReducedMotion() {
    if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      document.documentElement.classList.add("reduced-motion");
    }
  }

  bindNavigationState() {
    const currentPath = window.location.pathname.replace(/\/+$/, "") || "/";

    document.querySelectorAll("[data-nav-link]").forEach((link) => {
      const linkPath =
        new URL(link.href, window.location.origin).pathname.replace(/\/+$/, "") || "/";

      const dashboardSection =
        linkPath === "/" &&
        (
          currentPath === "/" ||
          currentPath.startsWith("/jobs/") ||
          currentPath.startsWith("/editor/")
        );

      const isActive =
        dashboardSection ||
        (
          linkPath !== "/" &&
          (currentPath === linkPath || currentPath.startsWith(`${linkPath}/`))
        );

      link.classList.toggle("is-active", isActive);

      if (isActive) {
        link.setAttribute("aria-current", "page");
      } else {
        link.removeAttribute("aria-current");
      }
    });

    const uploadButton = document.querySelector("[data-global-upload]");

    if (uploadButton) {
      uploadButton.hidden = currentPath === "/upload";
    }
  }
}

function bootNumenApp() {
  window.Numen = window.Numen || {};

  if (window.Numen.app) {
    return window.Numen.app;
  }

  try {
    window.Numen.app = new AppController();
    return window.Numen.app;
  } catch (error) {
    console.error("Numen UI failed to initialize:", error);
    return null;
  }
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", bootNumenApp, { once: true });
} else {
  bootNumenApp();
}
