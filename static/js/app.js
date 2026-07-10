/* ─ app.js ────────────────────────────────────────────────────────
   NeuroScan AI — Frontend Interactions
   Handles: drag-and-drop, file preview, form submission, loading state
   ─────────────────────────────────────────────────────────────────── */

"use strict";

// ── Reset loading overlay on page show (back/forward navigation) ────────────
window.addEventListener("pageshow", () => {
  const overlay = document.getElementById("loading-overlay");
  const btn     = document.getElementById("analyze-btn");
  if (overlay) overlay.hidden = true;
  if (btn)     btn.disabled   = false;
  const progBar = document.getElementById("upload-progress");
  const progTxt = document.getElementById("progress-text");
  if (progBar) progBar.style.width = "0%";
  if (progTxt) progTxt.textContent = "0%";
});

(function () {
  /* ── Element refs ───────────────────────────────────────────────── */
  const dropZone     = document.getElementById("drop-zone");
  const fileInput    = document.getElementById("mri-input");
  const dropContent  = document.getElementById("drop-content");
  const previewCont  = document.getElementById("preview-container");
  const previewImg   = document.getElementById("preview-img");
  const previewName  = document.getElementById("preview-name");
  const removeBtn    = document.getElementById("remove-btn");
  const analyzeBtn   = document.getElementById("analyze-btn");
  const uploadForm   = document.getElementById("upload-form");
  const loadingOv    = document.getElementById("loading-overlay");

  // Guard: only run if upload elements exist (index page only)
  if (!dropZone || !fileInput) return;

  /* ── Drag-and-drop ──────────────────────────────────────────────── */
  ["dragenter", "dragover"].forEach(evt =>
    dropZone.addEventListener(evt, e => {
      e.preventDefault();
      dropZone.classList.add("drag-over");
    })
  );

  ["dragleave", "drop"].forEach(evt =>
    dropZone.addEventListener(evt, e => {
      e.preventDefault();
      dropZone.classList.remove("drag-over");
    })
  );

  dropZone.addEventListener("drop", e => {
    const files = e.dataTransfer.files;
    if (files.length > 0) {
      handleFile(files[0]);
    }
  });

  /* ── Click-to-browse (the entire drop-zone opens file picker) ───── */
  dropZone.addEventListener("click", e => {
    if (e.target === removeBtn || e.target === fileInput) return;
    fileInput.click();
  });

  dropZone.addEventListener("keydown", e => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files.length > 0) handleFile(fileInput.files[0]);
  });

  /* ── Remove image ───────────────────────────────────────────────── */
  if (removeBtn) {
    removeBtn.addEventListener("click", e => {
      e.stopPropagation();
      resetPreview();
    });
  }

  /* ── Helpers ────────────────────────────────────────────────────── */
  const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/bmp", "image/webp"];
  const MAX_MB        = 20;

  function handleFile(file) {
    if (!ALLOWED_TYPES.includes(file.type)) {
      showDropError("Please upload a JPG, PNG, BMP, or WebP image.");
      return;
    }
    if (file.size > MAX_MB * 1024 * 1024) {
      showDropError(`File too large. Maximum size is ${MAX_MB} MB.`);
      return;
    }

    const reader = new FileReader();
    reader.onload = ev => {
      previewImg.src = ev.target.result;
      previewName.textContent = `${file.name}  (${(file.size / 1024).toFixed(1)} KB)`;
      dropContent.hidden  = true;
      previewCont.hidden  = false;
      analyzeBtn.disabled = false;

      // Assign file to input for form submission
      const dt = new DataTransfer();
      dt.items.add(file);
      fileInput.files = dt.files;
    };
    reader.readAsDataURL(file);
  }

  function resetPreview() {
    previewImg.src      = "";
    previewName.textContent = "";
    dropContent.hidden  = false;
    previewCont.hidden  = true;
    analyzeBtn.disabled = true;
    fileInput.value     = "";
  }

  function showDropError(msg) {
    // Flash the drop zone border red briefly
    dropZone.style.borderColor = "#e63946";
    dropZone.style.background  = "rgba(230,57,70,0.05)";
    setTimeout(() => {
      dropZone.style.borderColor = "";
      dropZone.style.background  = "";
    }, 2000);

    // Also show an alert if one exists or create a temporary one
    const existingAlert = document.querySelector(".alert-error");
    if (existingAlert) {
      existingAlert.querySelector("span:last-child").textContent = msg;
    }
    console.warn("[NeuroScan]", msg);
  }

  /* ── Form submit → show loading overlay ────────────────────────── */
  if (uploadForm && loadingOv) {
    uploadForm.addEventListener("submit", e => {
      if (fileInput.files.length === 0) {
        e.preventDefault();
        showDropError("Please select an image before analyzing.");
        return;
      }
      // Show loading state
      loadingOv.hidden = false;
      setTimeout(() => { analyzeBtn.disabled = true; }, 0);
      
      // Animate progress bar (fake progress until response returns)
      const progBar = document.getElementById("upload-progress");
      const progTxt = document.getElementById("progress-text");
      if (progBar && progTxt) {
        let pct = 0;
        // Fast to 30%, medium to 80%, slow to 98%
        const interval = setInterval(() => {
          if (pct < 30) pct += Math.random() * 5 + 2;
          else if (pct < 80) pct += Math.random() * 3 + 1;
          else if (pct < 98) pct += Math.random() * 0.5 + 0.1;
          
          if (pct >= 98) pct = 98;
          
          progBar.style.width = pct + "%";
          progTxt.textContent = Math.floor(pct) + "%";
        }, 300);
      }
    });
  }

  /* ── Animate confidence bars on result page ─────────────────────── */
  // (additional animation is also done inline in result.html)
  const confBar = document.getElementById("main-conf-bar");
  if (confBar) {
    const target = confBar.style.getPropertyValue("--target-width");
    confBar.style.width = "0%";
    requestAnimationFrame(() => {
      setTimeout(() => {
        confBar.style.transition = "width 1.2s cubic-bezier(0.22, 1, 0.36, 1)";
        confBar.style.width = target;
      }, 300);
    });
  }

})();
