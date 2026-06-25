const uploadForm = document.querySelector("form.upload-layout");
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const fileName = document.getElementById("fileName");
const submitButton = uploadForm ? uploadForm.querySelector('button[type="submit"]') : null;

function setSubmitting(isSubmitting) {
  if (!submitButton) {
    return;
  }

  submitButton.disabled = isSubmitting;
  submitButton.textContent = isSubmitting ? "Creating queued job..." : "Start transcription";
}

function showUploadError(message) {
  let alert = document.querySelector(".alert.alert-error");

  if (!alert) {
    alert = document.createElement("div");
    alert.className = "alert alert-error";
    uploadForm.parentElement.insertBefore(alert, uploadForm);
  }

  alert.textContent = message || "Upload failed.";
}

if (dropzone && fileInput) {
  ["dragenter", "dragover"].forEach((eventName) => {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((eventName) => {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (event) => {
    const files = event.dataTransfer.files;

    if (files.length) {
      fileInput.files = files;
      fileName.textContent = files[0].name;
    }
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) {
      fileName.textContent = fileInput.files[0].name;
    }
  });
}

if (uploadForm) {
  uploadForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    setSubmitting(true);

    try {
      const response = await fetch(uploadForm.action, {
        method: "POST",
        body: new FormData(uploadForm),
        headers: {
          Accept: "application/json",
        },
      });

      const payload = await response.json().catch(() => ({}));

      if (!response.ok) {
        throw new Error(payload.error || `Upload failed with HTTP ${response.status}`);
      }

      if (!payload.job_url) {
        throw new Error("Server accepted the upload but did not return a job URL.");
      }

      window.location.href = payload.job_url;
    } catch (error) {
      showUploadError(error.message);
      setSubmitting(false);
    }
  });
}
