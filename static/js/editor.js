function collectEditedText() {
  return [...document.querySelectorAll(".segment-card textarea")]
    .map((node) => node.value.trim())
    .filter(Boolean)
    .join("\n");
}

const downloadButton = document.getElementById("downloadEdited");
const copyButton = document.getElementById("copyEdited");

if (downloadButton) {
  downloadButton.addEventListener("click", () => {
    const blob = new Blob(
      [collectEditedText() + "\n"],
      {
        type: "text/plain;charset=utf-8",
      }
    );

    const link = document.createElement("a");

    link.href = URL.createObjectURL(blob);
    link.download = "edited_transcript.txt";
    link.click();

    URL.revokeObjectURL(link.href);
  });
}

if (copyButton) {
  copyButton.addEventListener("click", async () => {
    await navigator.clipboard.writeText(collectEditedText());

    copyButton.textContent = "Copied";

    setTimeout(() => {
      copyButton.textContent = "Copy text";
    }, 1200);
  });
}