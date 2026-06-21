document.addEventListener("click", (event) => {
  const copyButton = event.target.closest("[data-copy]");

  if (!copyButton) {
    return;
  }

  navigator.clipboard.writeText(copyButton.dataset.copy || "");
});