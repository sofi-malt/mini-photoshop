/* Mini Photo Shop — Web Studio Frontend
 * Talks to stateless FastAPI serverless backend (/api/*) on Vercel or locally.
 * Client holds original image, current image, Undo/Redo history, and handles
 * instant canvas zoom/pan/crop/drawing/split-compare and file export.
 */

(() => {
  "use strict";

  const MAX_UPLOAD_DIM = 1400;
  const MAX_HISTORY = 25;

  const PRESETS = [
    "Natural", "Bright", "Soft", "Clear",
    "Vintage", "Warm", "Cool", "Cinematic",
    "Dramatic", "Fade", "Black and White", "Sepia", "Classic",
  ];

  const HSL_COLORS = ["All", "Red", "Orange", "Yellow", "Green", "Aqua", "Blue", "Purple", "Magenta"];

  const DEFAULT_ADJUST = {
    exposure: 0,
    brightness: 0,
    contrast: 1,
    highlights: 0,
    shadows: 0,
    whites: 0,
    blacks: 0,
    temperature: 0,
    tint: 0,
    saturation: 1,
    vibrance: 0,
    hsl_target: "All",
    hsl_hue: 0,
    hsl_sat: 1,
    hsl_lum: 0,
    sharpness: 0,
  };

  const state = {
    originalUrl: null,
    originalBytes: 0,
    currentUrl: null,
    origImageObj: null,
    currImageObj: null,
    properties: null,
    histogram: null,
    metrics: null,
    history: [], // [{label, params, dataUrl, time, properties, histogram, metrics}]
    historyIdx: -1,
    activeTool: "move",
    activeModule: "adjust",
    histMode: "rgb",
    zoom: 1,
    panX: 0,
    panY: 0,
    beforeAfter: false,
    splitMode: false,
    splitRatio: 0.5,
    brushColor: "#3b82f6",
    brushSize: 12,
    brushOpacity: 1,
    shapeType: "rect",
    shapeFilled: false,
    textValue: "Mini Photo Shop",
    textSize: 32,
    cropRect: null, // {x, y, w, h} in image px
    isBusy: false,
    adjustBaseUrl: null,
    adjustState: { ...DEFAULT_ADJUST },
    adjustTimer: null,
    adjustSeq: 0,
    curriculum: null,
    secondaryMaskUrl: null,
    lastOpLabel: "",
  };

  const $ = (id) => document.getElementById(id);

  const el = {
    fileInput: $("fileInput"),
    btnOpen: $("btnOpen"),
    btnNew: $("btnNew"),
    btnUndo: $("btnUndo"),
    btnRedo: $("btnRedo"),
    btnFit: $("btnFit"),
    btnActual: $("btnActual"),
    btnZoomOut: $("btnZoomOut"),
    btnZoomIn: $("btnZoomIn"),
    btnBeforeAfter: $("btnBeforeAfter"),
    btnSplit: $("btnSplit"),
    btnReset: $("btnReset"),
    btnTheme: $("btnTheme"),
    btnExport: $("btnExport"),
    toolGrid: $("toolGrid"),
    toolOptionsBar: $("toolOptionsBar"),
    moduleNav: $("moduleNav"),
    canvasArea: $("canvasArea"),
    cropBar: $("cropBar"),
    cropRatio: $("cropRatio"),
    cropDimsLabel: $("cropDimsLabel"),
    btnApplyCrop: $("btnApplyCrop"),
    btnCancelCrop: $("btnCancelCrop"),
    compareBadge: $("compareBadge"),
    emptyState: $("emptyState"),
    btnEmptyOpen: $("btnEmptyOpen"),
    btnDemoImage: $("btnDemoImage"),
    canvasViewport: $("canvasViewport"),
    canvasStage: $("canvasStage"),
    mainCanvas: $("mainCanvas"),
    overlayCanvas: $("overlayCanvas"),
    splitLine: $("splitLine"),
    learningOverlay: $("learningOverlay"),
    btnCloseLearning: $("btnCloseLearning"),
    learningContent: $("learningContent"),
    busyPill: $("busyPill"),
    busyText: $("busyText"),
    inspectorTabs: $("inspectorTabs"),
    moduleControls: $("moduleControls"),
    histModePills: $("histModePills"),
    histCanvas: $("histCanvas"),
    statMin: $("statMin"),
    statMax: $("statMax"),
    statMean: $("statMean"),
    btnExportHist: $("btnExportHist"),
    eqTableBody: document.querySelector("#eqTable tbody"),
    propList: $("propList"),
    metricMse: $("metricMse"),
    metricSnr: $("metricSnr"),
    secondaryPreviewWrap: $("secondaryPreviewWrap"),
    btnClearToOrig: $("btnClearToOrig"),
    historyList: $("historyList"),
    statusMessage: $("statusMessage"),
    statusTool: $("statusTool"),
    statusDims: $("statusDims"),
    statusMode: $("statusMode"),
    statusZoom: $("statusZoom"),
    toastStack: $("toastStack"),
    newModal: $("newModal"),
    newWidth: $("newWidth"),
    newHeight: $("newHeight"),
    newBgColor: $("newBgColor"),
    btnNewCancel: $("btnNewCancel"),
    btnNewCreate: $("btnNewCreate"),
    exportModal: $("exportModal"),
    exportFormat: $("exportFormat"),
    exportQualityRow: $("exportQualityRow"),
    exportQualityVal: $("exportQualityVal"),
    exportQuality: $("exportQuality"),
    exportWidth: $("exportWidth"),
    exportHeight: $("exportHeight"),
    expOrigSize: $("expOrigSize"),
    expEstSize: $("expEstSize"),
    btnExportCancel: $("btnExportCancel"),
    btnExportDownload: $("btnExportDownload"),
  };

  const mainCtx = el.mainCanvas.getContext("2d");
  const overlayCtx = el.overlayCanvas.getContext("2d");
  const histCtx = el.histCanvas.getContext("2d");

  // -------------------------------------------------------------------------
  // Utilities
  // -------------------------------------------------------------------------

  function toast(msg, kind = "info") {
    const node = document.createElement("div");
    node.className = `toast ${kind}`;
    node.textContent = msg;
    el.toastStack.appendChild(node);
    setTimeout(() => node.remove(), 3600);
  }

  function formatBytes(bytes) {
    if (!bytes && bytes !== 0) return "—";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function setBusy(flag, text = "Processing…") {
    state.isBusy = flag;
    el.busyText.textContent = text;
    el.busyPill.classList.toggle("hidden", !flag);
  }

  function setStatus(msg) {
    el.statusMessage.textContent = msg;
  }

  function loadHtmlImage(dataUrl) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("Could not load image data."));
      img.src = dataUrl;
    });
  }

  function hasImage() {
    return Boolean(state.currentUrl && state.currImageObj);
  }

  function requireImage() {
    if (!hasImage()) {
      toast("Open an image or click 'Try Sample Photo' first.", "warning");
      return false;
    }
    return true;
  }

  function dataUrlBytes(url) {
    if (!url) return 0;
    const b64 = url.includes(",") ? url.split(",", 2)[1] : url;
    return Math.round((b64.length * 3) / 4);
  }

  function isAdjustDirty() {
    return Object.keys(DEFAULT_ADJUST).some((k) => state.adjustState[k] !== DEFAULT_ADJUST[k]);
  }

  function resetAdjustState() {
    state.adjustState = { ...DEFAULT_ADJUST };
    state.adjustBaseUrl = null;
    state.adjustSeq += 1;
    if (state.adjustTimer) {
      clearTimeout(state.adjustTimer);
      state.adjustTimer = null;
    }
  }

  function nowTime() {
    return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }

  // -------------------------------------------------------------------------
  // API Helpers
  // -------------------------------------------------------------------------

  async function apiJson(path, body = null, method = "POST") {
    const opts = { method, headers: {} };
    if (body !== null) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    const resp = await fetch(path, opts);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.detail || `Server error (${resp.status})`);
    }
    return data;
  }

  async function refreshAnalysis(dataUrl) {
    try {
      const res = await apiJson("/studio-api/properties", { image: dataUrl });
      state.properties = res.properties;
      state.histogram = res.histogram;
      renderProperties();
      renderHistogram();
    } catch (err) {
      toast(`Analysis error: ${err.message}`, "error");
    }
  }

  async function runOperation(operation, params = {}, label = operation, opts = {}) {
    if (!requireImage()) return null;
    const sourceUrl = opts.sourceUrl || state.currentUrl;
    const t0 = performance.now();
    if (!opts.silent) setBusy(true, `Running ${label}…`);

    try {
      const payload = {
        image: sourceUrl,
        operation,
        params,
      };
      // Avoid exceeding Vercel's 4.5 MB request payload limit by skipping original_image on previews or large photos.
      if (
        !opts.previewOnly &&
        state.originalUrl &&
        sourceUrl.length + state.originalUrl.length < 3_400_000
      ) {
        payload.original_image = state.originalUrl;
      }
      const res = await apiJson("/studio-api/process", payload);

      const imgObj = await loadHtmlImage(res.image);
      const elapsed = Math.round(performance.now() - t0);

      if (opts.previewOnly) {
        if (opts.seq !== undefined && opts.seq !== state.adjustSeq) return res;
        state.currentUrl = res.image;
        state.currImageObj = imgObj;
        state.properties = res.properties;
        state.histogram = res.histogram;
        state.metrics = res.metrics;
        renderCanvas();
        renderHistogram();
        renderProperties();
        setStatus(`Preview: ${label} (${elapsed} ms)`);
        return res;
      }

      if (res.meta && res.meta.mask_data_url) {
        state.secondaryMaskUrl = res.meta.mask_data_url;
      }

      await commitNewImage(res.image, imgObj, label, params, {
        properties: res.properties,
        histogram: res.histogram,
        metrics: res.metrics,
      });

      if (res.note) toast(res.note, "warning");
      if (res.meta && typeof res.meta.object_count === "number") {
        toast(`Detected ${res.meta.object_count} object(s).`, "success");
        setStatus(`${label}: ${res.meta.object_count} objects (${elapsed} ms)`);
      } else if (res.meta && res.meta.rotated_kernel) {
        setStatus(`${label} applied with 180° rotated kernel (${elapsed} ms)`);
      } else {
        setStatus(`${label} applied (${elapsed} ms)`);
      }

      if (opts.fitOnSizeChange) fitToScreen();
      return res;
    } catch (err) {
      toast(err.message, "error");
      setStatus(`Error: ${err.message}`);
      return null;
    } finally {
      if (!opts.silent) setBusy(false);
    }
  }

  // -------------------------------------------------------------------------
  // State / History Management
  // -------------------------------------------------------------------------

  async function setInitialImage(dataUrl, fileBytes = 0, name = "Image") {
    resetAdjustState();
    state.secondaryMaskUrl = null;
    state.beforeAfter = false;
    state.splitMode = false;
    state.cropRect = null;
    el.cropBar.classList.add("hidden");
    el.splitLine.classList.add("hidden");
    el.btnBeforeAfter.classList.remove("active");
    el.btnSplit.classList.remove("active");
    el.compareBadge.classList.add("hidden");

    const imgObj = await loadHtmlImage(dataUrl);
    state.originalUrl = dataUrl;
    state.originalBytes = fileBytes || dataUrlBytes(dataUrl);
    state.currentUrl = dataUrl;
    state.origImageObj = imgObj;
    state.currImageObj = imgObj;
    state.metrics = { mse: 0, snr_db: null };
    state.lastOpLabel = `Opened ${name}`;

    state.history = [
      {
        label: `Open: ${name}`,
        params: {},
        dataUrl,
        time: nowTime(),
        properties: null,
        histogram: null,
        metrics: { mse: 0, snr_db: null },
      },
    ];
    state.historyIdx = 0;

    el.emptyState.classList.add("hidden");
    el.canvasViewport.classList.remove("hidden");
    updateActionButtons();
    renderCanvas();
    fitToScreen();
    renderHistory();

    setBusy(true, "Analyzing image…");
    await refreshAnalysis(dataUrl);
    state.history[0].properties = state.properties;
    state.history[0].histogram = state.histogram;
    setBusy(false);
    setStatus(`Loaded ${name} (${imgObj.width}×${imgObj.height})`);
    updateStatusBar();
  }

  async function commitNewImage(dataUrl, imgObj, label, params = {}, extra = {}) {
    resetAdjustState();
    state.currentUrl = dataUrl;
    state.currImageObj = imgObj;
    state.lastOpLabel = label;

    if (extra.properties) state.properties = extra.properties;
    if (extra.histogram) state.histogram = extra.histogram;
    if (extra.metrics !== undefined) state.metrics = extra.metrics;

    // Clear redo branch
    if (state.historyIdx < state.history.length - 1) {
      state.history = state.history.slice(0, state.historyIdx + 1);
    }
    state.history.push({
      label,
      params,
      dataUrl,
      time: nowTime(),
      properties: state.properties,
      histogram: state.histogram,
      metrics: state.metrics,
    });
    if (state.history.length > MAX_HISTORY) {
      state.history.shift();
    }
    state.historyIdx = state.history.length - 1;

    updateActionButtons();
    renderCanvas();
    renderHistogram();
    renderProperties();
    renderHistory();
    updateStatusBar();
  }

  async function restoreHistoryIndex(idx) {
    if (idx < 0 || idx >= state.history.length) return;
    resetAdjustState();
    const item = state.history[idx];
    const imgObj = await loadHtmlImage(item.dataUrl);
    state.historyIdx = idx;
    state.currentUrl = item.dataUrl;
    state.currImageObj = imgObj;
    state.lastOpLabel = item.label;
    state.properties = item.properties;
    state.histogram = item.histogram;
    state.metrics = item.metrics;
    state.cropRect = null;
    el.cropBar.classList.add("hidden");

    renderCanvas();
    updateActionButtons();
    renderHistory();
    updateStatusBar();

    if (!state.properties || !state.histogram) {
      await refreshAnalysis(item.dataUrl);
    } else {
      renderHistogram();
      renderProperties();
    }
    if (state.activeModule === "adjust") renderModuleControls();
    setStatus(`Restored step: ${item.label}`);
  }

  function updateActionButtons() {
    const loaded = hasImage();
    el.btnUndo.disabled = state.historyIdx <= 0;
    el.btnRedo.disabled = state.historyIdx < 0 || state.historyIdx >= state.history.length - 1;
    el.btnReset.disabled = !loaded || state.historyIdx <= 0;
    el.btnClearToOrig.disabled = !loaded || state.historyIdx <= 0;
    el.btnBeforeAfter.disabled = !loaded;
    el.btnSplit.disabled = !loaded;
    el.btnExport.disabled = !loaded;
    el.btnExportHist.disabled = !loaded || !state.histogram;
  }

  // -------------------------------------------------------------------------
  // Upload & Procedural Demo Sample
  // -------------------------------------------------------------------------

  async function handleFileUpload(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      toast("Please choose a valid image file (PNG, JPG, BMP, WebP).", "error");
      return;
    }
    setBusy(true, "Loading image…");
    try {
      const dataUrl = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = () => reject(new Error("Failed to read file."));
        reader.readAsDataURL(file);
      });
      const rawImg = await loadHtmlImage(dataUrl);
      const largest = Math.max(rawImg.width, rawImg.height);
      let finalUrl = dataUrl;
      if (largest > MAX_UPLOAD_DIM) {
        const scale = MAX_UPLOAD_DIM / largest;
        const c = document.createElement("canvas");
        c.width = Math.round(rawImg.width * scale);
        c.height = Math.round(rawImg.height * scale);
        c.getContext("2d").drawImage(rawImg, 0, 0, c.width, c.height);
        const isPng = file.type === "image/png";
        finalUrl = isPng ? c.toDataURL("image/png") : c.toDataURL("image/jpeg", 0.92);
        toast(`Resized ${rawImg.width}×${rawImg.height} → ${c.width}×${c.height} for fast web editing.`, "info");
      } else if (file.type === "image/webp" || file.type === "image/bmp") {
        // Normalize WebP/BMP cleanly for consistent editing
        const c = document.createElement("canvas");
        c.width = rawImg.width;
        c.height = rawImg.height;
        c.getContext("2d").drawImage(rawImg, 0, 0);
        finalUrl = c.toDataURL("image/png");
      }
      // Also guard payload size for Vercel's 4.5MB limit (leaving room when original_image is also sent)
      if (finalUrl.length > 1_700_000) {
        const c = document.createElement("canvas");
        c.width = rawImg.width > MAX_UPLOAD_DIM ? Math.round(rawImg.width * (MAX_UPLOAD_DIM / largest)) : rawImg.width;
        c.height = rawImg.height > MAX_UPLOAD_DIM ? Math.round(rawImg.height * (MAX_UPLOAD_DIM / largest)) : rawImg.height;
        c.getContext("2d").drawImage(rawImg, 0, 0, c.width, c.height);
        finalUrl = c.toDataURL("image/jpeg", 0.88);
        toast("Compressed transport copy to stay under serverless upload limit.", "info");
      }
      await setInitialImage(finalUrl, file.size, file.name);
      toast(`Opened ${file.name}`, "success");
    } catch (err) {
      toast(err.message, "error");
      setBusy(false);
    }
  }

  async function generateSamplePhoto() {
    const c = document.createElement("canvas");
    c.width = 900;
    c.height = 600;
    const ctx = c.getContext("2d");

    // Rich sunset-to-indigo sky gradient
    const sky = ctx.createLinearGradient(0, 0, 0, 380);
    sky.addColorStop(0, "#102046");
    sky.addColorStop(0.45, "#2f5d9f");
    sky.addColorStop(0.8, "#d97757");
    sky.addColorStop(1, "#f6c667");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, 900, 380);

    // Sun glow
    const sun = ctx.createRadialGradient(640, 260, 12, 640, 260, 120);
    sun.addColorStop(0, "#fff8dc");
    sun.addColorStop(0.3, "rgba(255, 224, 130, 0.85)");
    sun.addColorStop(1, "rgba(255, 160, 60, 0)");
    ctx.fillStyle = sun;
    ctx.beginPath();
    ctx.arc(640, 260, 120, 0, Math.PI * 2);
    ctx.fill();

    // Distant mountains
    ctx.fillStyle = "#263656";
    ctx.beginPath();
    ctx.moveTo(0, 380);
    ctx.lineTo(140, 250);
    ctx.lineTo(290, 330);
    ctx.lineTo(440, 210);
    ctx.lineTo(610, 340);
    ctx.lineTo(770, 240);
    ctx.lineTo(900, 330);
    ctx.lineTo(900, 380);
    ctx.closePath();
    ctx.fill();

    // Near mountains
    ctx.fillStyle = "#142038";
    ctx.beginPath();
    ctx.moveTo(0, 400);
    ctx.lineTo(180, 305);
    ctx.lineTo(350, 385);
    ctx.lineTo(540, 290);
    ctx.lineTo(720, 380);
    ctx.lineTo(900, 315);
    ctx.lineTo(900, 400);
    ctx.closePath();
    ctx.fill();

    // Water reflection
    const water = ctx.createLinearGradient(0, 380, 0, 600);
    water.addColorStop(0, "#243b61");
    water.addColorStop(1, "#0b1323");
    ctx.fillStyle = water;
    ctx.fillRect(0, 380, 900, 220);

    // Subtle shimmer bars on water
    for (let i = 0; i < 24; i++) {
      const y = 392 + i * 8;
      const w = Math.max(22, 190 - i * 6);
      ctx.fillStyle = `rgba(255, 220, 140, ${0.35 - i * 0.012})`;
      ctx.fillRect(640 - w / 2 + Math.sin(i * 1.4) * 14, y, w, 3);
    }

    // Crisp calibration patches in bottom-left for CV/histogram/HSL testing
    const swatches = ["#ef4444", "#f97316", "#eab308", "#22c55e", "#06b6d4", "#3b82f6", "#a855f7", "#ec4899"];
    swatches.forEach((col, i) => {
      ctx.fillStyle = col;
      ctx.fillRect(28 + i * 32, 536, 28, 36);
    });
    // Crisp high-contrast geometric targets for contour/edge/corner detection
    ctx.fillStyle = "#f8fafc";
    ctx.fillRect(720, 480, 48, 48);
    ctx.beginPath();
    ctx.arc(818, 504, 24, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 2;
    ctx.strokeRect(24, 532, 260, 44);

    // Title watermark
    ctx.fillStyle = "rgba(255,255,255,0.85)";
    ctx.font = "600 18px Segoe UI, sans-serif";
    ctx.fillText("CV Calibration & Sunset Sample", 28, 42);

    const url = c.toDataURL("image/png");
    await setInitialImage(url, dataUrlBytes(url), "sample_scene.png");
    toast("Sample scene loaded — try Adjust, CV Tools, Ch.4 Frequency, or Ch.5 Restoration!", "success");
  }

  // -------------------------------------------------------------------------
  // Canvas Rendering, Zoom & Pan
  // -------------------------------------------------------------------------

  function renderCanvas() {
    if (!hasImage()) return;
    const w = state.currImageObj.width;
    const h = state.currImageObj.height;
    el.mainCanvas.width = w;
    el.mainCanvas.height = h;
    el.overlayCanvas.width = w;
    el.overlayCanvas.height = h;

    mainCtx.clearRect(0, 0, w, h);
    if (state.beforeAfter && state.origImageObj) {
      mainCtx.drawImage(state.origImageObj, 0, 0, w, h);
      el.compareBadge.classList.remove("hidden");
    } else if (state.splitMode && state.origImageObj) {
      const splitX = Math.round(w * state.splitRatio);
      mainCtx.drawImage(state.currImageObj, 0, 0, w, h);
      mainCtx.save();
      mainCtx.beginPath();
      mainCtx.rect(0, 0, splitX, h);
      mainCtx.clip();
      mainCtx.drawImage(state.origImageObj, 0, 0, w, h);
      mainCtx.restore();
      el.splitLine.style.left = `${state.splitRatio * 100}%`;
      el.compareBadge.classList.add("hidden");
    } else {
      mainCtx.drawImage(state.currImageObj, 0, 0, w, h);
      el.compareBadge.classList.add("hidden");
    }

    renderOverlay();
    applyCanvasTransform();
  }

  function applyCanvasTransform() {
    el.canvasStage.style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
    updateStatusBar();
  }

  function fitToScreen() {
    if (!hasImage()) return;
    const rect = el.canvasViewport.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    const pad = 40;
    const zx = (rect.width - pad) / state.currImageObj.width;
    const zy = (rect.height - pad) / state.currImageObj.height;
    state.zoom = Math.max(0.05, Math.min(zx, zy, 3));
    state.panX = 0;
    state.panY = 0;
    applyCanvasTransform();
  }

  function setZoom(newZoom) {
    state.zoom = Math.max(0.05, Math.min(8, newZoom));
    applyCanvasTransform();
  }

  function updateStatusBar() {
    const toolName = state.activeTool.charAt(0).toUpperCase() + state.activeTool.slice(1);
    el.statusTool.textContent = `Tool: ${toolName}`;
    el.statusZoom.textContent = `Zoom: ${Math.round(state.zoom * 100)}%`;
    if (hasImage()) {
      el.statusDims.textContent = `Dimensions: ${state.currImageObj.width}×${state.currImageObj.height}`;
      el.statusMode.textContent = `Mode: ${state.properties ? state.properties.color_mode : "—"}`;
    } else {
      el.statusDims.textContent = "Dimensions: —";
      el.statusMode.textContent = "Mode: —";
    }
  }

  function renderOverlay() {
    const w = el.overlayCanvas.width;
    const h = el.overlayCanvas.height;
    overlayCtx.clearRect(0, 0, w, h);

    if (state.activeTool === "crop" && state.cropRect && state.cropRect.w > 1 && state.cropRect.h > 1) {
      const { x, y, w: rw, h: rh } = state.cropRect;
      overlayCtx.fillStyle = "rgba(0,0,0,0.52)";
      overlayCtx.fillRect(0, 0, w, h);
      overlayCtx.clearRect(x, y, rw, rh);

      overlayCtx.strokeStyle = "#3b82f6";
      overlayCtx.lineWidth = Math.max(2, 2 / state.zoom);
      overlayCtx.strokeRect(x, y, rw, rh);

      // Rule of thirds
      overlayCtx.strokeStyle = "rgba(255,255,255,0.4)";
      overlayCtx.lineWidth = Math.max(1, 1 / state.zoom);
      for (let i = 1; i <= 2; i++) {
        overlayCtx.beginPath();
        overlayCtx.moveTo(x + (rw * i) / 3, y);
        overlayCtx.lineTo(x + (rw * i) / 3, y + rh);
        overlayCtx.moveTo(x, y + (rh * i) / 3);
        overlayCtx.lineTo(x + rw, y + (rh * i) / 3);
        overlayCtx.stroke();
      }
      el.cropDimsLabel.textContent = `${Math.round(rw)} × ${Math.round(rh)} px`;
    }
  }

  function canvasPointFromEvent(e) {
    const rect = el.mainCanvas.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * el.mainCanvas.width;
    const y = ((e.clientY - rect.top) / rect.height) * el.mainCanvas.height;
    return { x, y };
  }

  // -------------------------------------------------------------------------
  // Interactive Canvas Tools (Pan, Crop, Brush, Pencil, Eraser, Shape, Text, Eyedropper)
  // -------------------------------------------------------------------------

  let pointerActive = false;
  let dragStart = null;
  let panStart = null;
  let drawPoints = [];
  let splitting = false;

  function selectTool(tool) {
    state.activeTool = tool;
    document.querySelectorAll(".tool-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tool === tool);
    });
    el.canvasViewport.classList.remove("tool-cross", "tool-text");
    if (["crop", "brush", "pencil", "eraser", "shape", "eyedropper"].includes(tool)) {
      el.canvasViewport.classList.add("tool-cross");
    } else if (tool === "text") {
      el.canvasViewport.classList.add("tool-text");
    }

    el.cropBar.classList.toggle("hidden", tool !== "crop" || !hasImage());
    if (tool !== "crop") {
      state.cropRect = null;
      renderOverlay();
    }
    renderToolOptions();
    updateStatusBar();
  }

  function renderToolOptions() {
    const t = state.activeTool;
    if (["brush", "pencil", "eraser"].includes(t)) {
      el.toolOptionsBar.innerHTML = `
        ${t !== "eraser" ? `<div class="tool-opt-row"><span>Color</span><input id="optColor" type="color" value="${state.brushColor}"/></div>` : ""}
        <div class="tool-opt-row"><span>Size</span><strong>${state.brushSize}px</strong></div>
        <input id="optSize" type="range" min="1" max="80" value="${state.brushSize}"/>
        ${t === "brush" ? `<div class="tool-opt-row"><span>Opacity</span><strong>${Math.round(state.brushOpacity * 100)}%</strong></div><input id="optOpacity" type="range" min="10" max="100" value="${Math.round(state.brushOpacity * 100)}"/>` : ""}
      `;
      const c = $("optColor");
      if (c) c.oninput = () => { state.brushColor = c.value; };
      $("optSize").oninput = (ev) => { state.brushSize = Number(ev.target.value); renderToolOptions(); };
      const op = $("optOpacity");
      if (op) op.oninput = (ev) => { state.brushOpacity = Number(ev.target.value) / 100; renderToolOptions(); };
    } else if (t === "shape") {
      el.toolOptionsBar.innerHTML = `
        <div class="tool-opt-row"><span>Shape</span>
          <select id="optShape">
            <option value="rect" ${state.shapeType === "rect" ? "selected" : ""}>Rectangle</option>
            <option value="ellipse" ${state.shapeType === "ellipse" ? "selected" : ""}>Ellipse</option>
            <option value="line" ${state.shapeType === "line" ? "selected" : ""}>Line</option>
            <option value="arrow" ${state.shapeType === "arrow" ? "selected" : ""}>Arrow</option>
          </select>
        </div>
        <div class="tool-opt-row"><span>Color</span><input id="optColor" type="color" value="${state.brushColor}"/></div>
        <div class="tool-opt-row"><span>Stroke</span><strong>${state.brushSize}px</strong></div>
        <input id="optSize" type="range" min="1" max="30" value="${Math.min(30, state.brushSize)}"/>
        <label class="check-row" style="margin:0"><input id="optFilled" type="checkbox" ${state.shapeFilled ? "checked" : ""}/> Filled</label>
      `;
      $("optShape").onchange = (ev) => { state.shapeType = ev.target.value; };
      $("optColor").oninput = (ev) => { state.brushColor = ev.target.value; };
      $("optSize").oninput = (ev) => { state.brushSize = Number(ev.target.value); renderToolOptions(); };
      $("optFilled").onchange = (ev) => { state.shapeFilled = ev.target.checked; };
    } else if (t === "text") {
      el.toolOptionsBar.innerHTML = `
        <input id="optText" type="text" value="${state.textValue.replace(/"/g, "&quot;")}" placeholder="Text to stamp"/>
        <div class="tool-opt-row"><span>Color</span><input id="optColor" type="color" value="${state.brushColor}"/></div>
        <div class="tool-opt-row"><span>Size</span><strong>${state.textSize}px</strong></div>
        <input id="optTextSize" type="range" min="12" max="120" value="${state.textSize}"/>
      `;
      $("optText").oninput = (ev) => { state.textValue = ev.target.value; };
      $("optColor").oninput = (ev) => { state.brushColor = ev.target.value; };
      $("optTextSize").oninput = (ev) => { state.textSize = Number(ev.target.value); renderToolOptions(); };
    } else if (t === "eyedropper") {
      el.toolOptionsBar.innerHTML = `<div class="tool-opt-row"><span>Picked</span><input id="optColor" type="color" value="${state.brushColor}"/><strong>${state.brushColor}</strong></div>`;
      $("optColor").oninput = (ev) => { state.brushColor = ev.target.value; renderToolOptions(); };
    } else {
      el.toolOptionsBar.innerHTML = "";
    }
  }

  function applyCropBox(rawStart, rawEnd) {
    const w = el.mainCanvas.width;
    const h = el.mainCanvas.height;
    let x1 = Math.max(0, Math.min(w, rawStart.x));
    let y1 = Math.max(0, Math.min(h, rawStart.y));
    let x2 = Math.max(0, Math.min(w, rawEnd.x));
    let y2 = Math.max(0, Math.min(h, rawEnd.y));
    let rw = Math.abs(x2 - x1);
    let rh = Math.abs(y2 - y1);
    const ratioVal = el.cropRatio.value;
    if (ratioVal !== "free" && rw > 2 && rh > 2) {
      const r = Number(ratioVal);
      if (rw / rh > r) rw = rh * r;
      else rh = rw / r;
    }
    const x = x2 >= x1 ? x1 : x1 - rw;
    const y = y2 >= y1 ? y1 : y1 - rh;
    state.cropRect = {
      x: Math.max(0, x),
      y: Math.max(0, y),
      w: Math.min(w - Math.max(0, x), rw),
      h: Math.min(h - Math.max(0, y), rh),
    };
  }

  function drawShapeOnCtx(ctx, start, end, shape, color, size, filled) {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = size;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    if (shape === "rect") {
      const x = Math.min(start.x, end.x);
      const y = Math.min(start.y, end.y);
      const rw = Math.abs(end.x - start.x);
      const rh = Math.abs(end.y - start.y);
      if (filled) ctx.fillRect(x, y, rw, rh);
      else ctx.strokeRect(x, y, rw, rh);
    } else if (shape === "ellipse") {
      const cx = (start.x + end.x) / 2;
      const cy = (start.y + end.y) / 2;
      const rx = Math.abs(end.x - start.x) / 2;
      const ry = Math.abs(end.y - start.y) / 2;
      ctx.beginPath();
      ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
      if (filled) ctx.fill();
      else ctx.stroke();
    } else if (shape === "line" || shape === "arrow") {
      ctx.beginPath();
      ctx.moveTo(start.x, start.y);
      ctx.lineTo(end.x, end.y);
      ctx.stroke();
      if (shape === "arrow") {
        const ang = Math.atan2(end.y - start.y, end.x - start.x);
        const head = Math.max(10, size * 3.2);
        ctx.beginPath();
        ctx.moveTo(end.x, end.y);
        ctx.lineTo(end.x - head * Math.cos(ang - Math.PI / 6), end.y - head * Math.sin(ang - Math.PI / 6));
        ctx.lineTo(end.x - head * Math.cos(ang + Math.PI / 6), end.y - head * Math.sin(ang + Math.PI / 6));
        ctx.closePath();
        ctx.fill();
      }
    }
    ctx.restore();
  }

  el.splitLine.addEventListener("pointerdown", (e) => {
    e.stopPropagation();
    splitting = true;
    el.splitLine.setPointerCapture(e.pointerId);
  });

  el.canvasViewport.addEventListener("pointerdown", async (e) => {
    if (!hasImage() || e.button !== 0 || splitting) return;
    const t = state.activeTool;
    if (t === "move") {
      pointerActive = true;
      panStart = { x: e.clientX - state.panX, y: e.clientY - state.panY };
      el.canvasViewport.classList.add("panning");
      el.canvasViewport.setPointerCapture(e.pointerId);
      return;
    }

    const pt = canvasPointFromEvent(e);
    if (t === "eyedropper") {
      const px = mainCtx.getImageData(
        Math.max(0, Math.min(el.mainCanvas.width - 1, Math.floor(pt.x))),
        Math.max(0, Math.min(el.mainCanvas.height - 1, Math.floor(pt.y))),
        1, 1
      ).data;
      const hex = `#${[px[0], px[1], px[2]].map((v) => v.toString(16).padStart(2, "0")).join("")}`;
      state.brushColor = hex;
      renderToolOptions();
      toast(`Picked color ${hex}`, "success");
      return;
    }

    if (t === "text") {
      const txt = state.textValue.trim();
      if (!txt) return toast("Enter text in the left tool options first.", "warning");
      const c = document.createElement("canvas");
      c.width = el.mainCanvas.width;
      c.height = el.mainCanvas.height;
      const ctx = c.getContext("2d");
      ctx.drawImage(state.currImageObj, 0, 0);
      ctx.fillStyle = state.brushColor;
      ctx.font = `700 ${state.textSize}px Segoe UI, Inter, sans-serif`;
      ctx.textBaseline = "top";
      ctx.fillText(txt, pt.x, pt.y);
      const url = c.toDataURL("image/png");
      const imgObj = await loadHtmlImage(url);
      await commitNewImage(url, imgObj, `Text: "${txt}"`, { x: Math.round(pt.x), y: Math.round(pt.y) });
      refreshAnalysis(url);
      return;
    }

    pointerActive = true;
    dragStart = pt;
    drawPoints = [pt];
    el.canvasViewport.setPointerCapture(e.pointerId);
  });

  el.canvasViewport.addEventListener("pointermove", (e) => {
    if (splitting) {
      const rect = el.mainCanvas.getBoundingClientRect();
      state.splitRatio = Math.max(0.02, Math.min(0.98, (e.clientX - rect.left) / rect.width));
      renderCanvas();
      return;
    }
    if (!pointerActive || !hasImage()) return;
    const t = state.activeTool;
    if (t === "move" && panStart) {
      state.panX = e.clientX - panStart.x;
      state.panY = e.clientY - panStart.y;
      applyCanvasTransform();
      return;
    }
    const pt = canvasPointFromEvent(e);
    if (t === "crop" && dragStart) {
      applyCropBox(dragStart, pt);
      renderOverlay();
      return;
    }
    if (t === "shape" && dragStart) {
      renderOverlay();
      drawShapeOnCtx(overlayCtx, dragStart, pt, state.shapeType, state.brushColor, state.brushSize, state.shapeFilled);
      return;
    }
    if (["brush", "pencil", "eraser"].includes(t)) {
      drawPoints.push(pt);
      overlayCtx.clearRect(0, 0, el.overlayCanvas.width, el.overlayCanvas.height);
      overlayCtx.save();
      overlayCtx.strokeStyle = t === "eraser" ? "#ffffff" : state.brushColor;
      overlayCtx.globalAlpha = t === "brush" ? state.brushOpacity : 1;
      overlayCtx.lineWidth = t === "pencil" ? Math.max(1, Math.min(12, state.brushSize)) : state.brushSize;
      overlayCtx.lineCap = t === "pencil" ? "square" : "round";
      overlayCtx.lineJoin = "round";
      overlayCtx.beginPath();
      drawPoints.forEach((p, i) => (i === 0 ? overlayCtx.moveTo(p.x, p.y) : overlayCtx.lineTo(p.x, p.y)));
      overlayCtx.stroke();
      overlayCtx.restore();
    }
  });

  async function finishPointer(e) {
    if (splitting) {
      splitting = false;
      return;
    }
    if (!pointerActive || !hasImage()) return;
    pointerActive = false;
    el.canvasViewport.classList.remove("panning");
    const t = state.activeTool;

    if (t === "move") {
      panStart = null;
      return;
    }
    if (t === "crop") {
      dragStart = null;
      renderOverlay();
      return;
    }
    const endPt = canvasPointFromEvent(e);
    if (t === "shape" && dragStart) {
      const c = document.createElement("canvas");
      c.width = el.mainCanvas.width;
      c.height = el.mainCanvas.height;
      const ctx = c.getContext("2d");
      ctx.drawImage(state.currImageObj, 0, 0);
      drawShapeOnCtx(ctx, dragStart, endPt, state.shapeType, state.brushColor, state.brushSize, state.shapeFilled);
      overlayCtx.clearRect(0, 0, el.overlayCanvas.width, el.overlayCanvas.height);
      dragStart = null;
      const url = c.toDataURL("image/png");
      const imgObj = await loadHtmlImage(url);
      await commitNewImage(url, imgObj, `Shape: ${state.shapeType}`);
      refreshAnalysis(url);
      return;
    }
    if (["brush", "pencil", "eraser"].includes(t) && drawPoints.length > 0) {
      const c = document.createElement("canvas");
      c.width = el.mainCanvas.width;
      c.height = el.mainCanvas.height;
      const ctx = c.getContext("2d");
      ctx.drawImage(state.currImageObj, 0, 0);
      ctx.save();
      ctx.strokeStyle = t === "eraser" ? "#ffffff" : state.brushColor;
      ctx.globalAlpha = t === "brush" ? state.brushOpacity : 1;
      ctx.lineWidth = t === "pencil" ? Math.max(1, Math.min(12, state.brushSize)) : state.brushSize;
      ctx.lineCap = t === "pencil" ? "square" : "round";
      ctx.lineJoin = "round";
      ctx.beginPath();
      drawPoints.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
      if (drawPoints.length === 1) ctx.lineTo(drawPoints[0].x + 0.1, drawPoints[0].y + 0.1);
      ctx.stroke();
      ctx.restore();
      drawPoints = [];
      overlayCtx.clearRect(0, 0, el.overlayCanvas.width, el.overlayCanvas.height);
      const url = c.toDataURL("image/png");
      const imgObj = await loadHtmlImage(url);
      await commitNewImage(url, imgObj, `${t.charAt(0).toUpperCase() + t.slice(1)} stroke`);
      refreshAnalysis(url);
    }
  }

  el.canvasViewport.addEventListener("pointerup", finishPointer);
  el.canvasViewport.addEventListener("pointercancel", finishPointer);

  el.canvasViewport.addEventListener("wheel", (e) => {
    if (!hasImage()) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    setZoom(state.zoom * factor);
  }, { passive: false });

  el.btnApplyCrop.onclick = async () => {
    if (!state.cropRect || state.cropRect.w < 4 || state.cropRect.h < 4) {
      return toast("Drag a crop region on the image first.", "warning");
    }
    const r = state.cropRect;
    state.cropRect = null;
    await runOperation(
      "crop",
      { x: Math.round(r.x), y: Math.round(r.y), width: Math.round(r.w), height: Math.round(r.h) },
      "Crop",
      { fitOnSizeChange: true }
    );
    selectTool("move");
  };
  el.btnCancelCrop.onclick = () => { state.cropRect = null; selectTool("move"); };

  // -------------------------------------------------------------------------
  // Drag & Drop Upload
  // -------------------------------------------------------------------------

  ["dragenter", "dragover"].forEach((evName) => {
    el.canvasArea.addEventListener(evName, (e) => {
      e.preventDefault();
      el.canvasArea.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach((evName) => {
    el.canvasArea.addEventListener(evName, (e) => {
      e.preventDefault();
      if (evName === "drop" || !el.canvasArea.contains(e.relatedTarget)) {
        el.canvasArea.classList.remove("drag-over");
      }
    });
  });
  el.canvasArea.addEventListener("drop", (e) => {
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) handleFileUpload(file);
  });

  // -------------------------------------------------------------------------
  // Right Inspector — Histogram, Properties, History
  // -------------------------------------------------------------------------

  function renderHistogram() {
    const w = el.histCanvas.width;
    const h = el.histCanvas.height;
    histCtx.clearRect(0, 0, w, h);
    if (!state.histogram) return;

    const padB = 6;
    const drawCurve = (arr, stroke, fill = null) => {
      const maxV = Math.max(...arr, 1e-9);
      histCtx.beginPath();
      histCtx.moveTo(0, h - padB);
      for (let i = 0; i < arr.length; i++) {
        const x = (i / (arr.length - 1)) * w;
        const y = h - padB - (arr[i] / maxV) * (h - padB - 8);
        histCtx.lineTo(x, y);
      }
      if (fill) {
        histCtx.lineTo(w, h - padB);
        histCtx.closePath();
        histCtx.fillStyle = fill;
        histCtx.fill();
      }
      histCtx.strokeStyle = stroke;
      histCtx.lineWidth = 1.4;
      histCtx.stroke();
    };

    if (state.histMode === "gray") {
      drawCurve(state.histogram.channels.gray, "#94a3b8", "rgba(148,163,184,0.28)");
    } else if (state.histMode === "cdf") {
      drawCurve(state.histogram.cdf, "#3b82f6", "rgba(59,130,246,0.18)");
    } else if (state.histogram.channels.r) {
      drawCurve(state.histogram.channels.r, "rgba(239,68,68,0.9)", "rgba(239,68,68,0.14)");
      drawCurve(state.histogram.channels.g, "rgba(34,197,94,0.9)", "rgba(34,197,94,0.14)");
      drawCurve(state.histogram.channels.b, "rgba(59,130,246,0.95)", "rgba(59,130,246,0.16)");
    } else {
      drawCurve(state.histogram.channels.gray, "#94a3b8", "rgba(148,163,184,0.28)");
    }

    const stats = state.histogram.statistics;
    el.statMin.textContent = stats.minimum;
    el.statMax.textContent = stats.maximum;
    el.statMean.textContent = stats.mean;

    // Render full 256-row equalization table
    const rows = state.histogram.equalization_table || [];
    el.eqTableBody.innerHTML = rows
      .filter((r) => r.frequency > 0 || r.intensity % 16 === 0 || r.intensity === 255)
      .map(
        (r) =>
          `<tr><td>${r.intensity}</td><td>${r.frequency}</td><td>${r.probability.toFixed(4)}</td><td>${r.cdf.toFixed(3)}</td><td>${r.mapped_intensity}</td></tr>`
      )
      .join("");
  }

  function renderProperties() {
    const p = state.properties;
    if (!p) return;
    el.propList.innerHTML = `
      <dt>Dimensions</dt><dd>${p.dimensions}</dd>
      <dt>Color Mode</dt><dd>${p.color_mode}</dd>
      <dt>Channels</dt><dd>${p.channels}</dd>
      <dt>Bits / Pixel</dt><dd>${p.bits_per_pixel}</dd>
      <dt>Gray Levels</dt><dd>${p.gray_levels}</dd>
      <dt>Uncompressed</dt><dd>${formatBytes(p.file_size_bytes)}</dd>
      <dt>Transport</dt><dd>${formatBytes(dataUrlBytes(state.currentUrl))}</dd>
    `;
    el.metricMse.textContent = state.metrics && state.metrics.mse !== null ? state.metrics.mse.toFixed(2) : "—";
    el.metricSnr.textContent =
      state.metrics && state.metrics.snr_db !== null
        ? `${state.metrics.snr_db.toFixed(2)} dB`
        : state.metrics && state.metrics.mse === 0
        ? "∞ (Identical)"
        : "—";

    if (state.secondaryMaskUrl) {
      el.secondaryPreviewWrap.innerHTML = `<img src="${state.secondaryMaskUrl}" alt="Secondary mask preview" />`;
    }
    updateStatusBar();
  }

  function renderHistory() {
    if (!state.history.length) {
      el.historyList.innerHTML = `<li class="muted empty-hist">No operations yet.</li>`;
      return;
    }
    el.historyList.innerHTML = state.history
      .map(
        (item, idx) =>
          `<li class="history-item ${idx === state.historyIdx ? "current" : ""}" data-idx="${idx}">
            <span>${item.label}</span>
            <small>${item.time}</small>
          </li>`
      )
      .join("");
    el.historyList.querySelectorAll(".history-item").forEach((li) => {
      li.onclick = () => restoreHistoryIndex(Number(li.dataset.idx));
    });
  }

  // -------------------------------------------------------------------------
  // Module Controls Builder (ALL 9 Modules)
  // -------------------------------------------------------------------------

  function sliderRowHtml(id, label, min, max, step, value, fmt = (v) => v) {
    return `
      <div class="slider-row">
        <div class="slider-head"><span>${label}</span><strong id="val_${id}">${fmt(value)}</strong></div>
        <input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${value}" />
      </div>
    `;
  }

  function bindSlider(id, fmt = (v) => v, onChange = null) {
    const input = $(id);
    const valEl = $(`val_${id}`);
    if (!input) return;
    input.oninput = () => {
      const v = Number(input.value);
      if (valEl) valEl.textContent = fmt(v);
      if (onChange) onChange(v);
    };
  }

  function scheduleAdjustPreview() {
    if (!hasImage()) return;
    if (!state.adjustBaseUrl) state.adjustBaseUrl = state.currentUrl;
    if (state.adjustTimer) clearTimeout(state.adjustTimer);
    const seq = ++state.adjustSeq;
    state.adjustTimer = setTimeout(async () => {
      if (!isAdjustDirty()) {
        const imgObj = await loadHtmlImage(state.adjustBaseUrl);
        state.currentUrl = state.adjustBaseUrl;
        state.currImageObj = imgObj;
        renderCanvas();
        return;
      }
      await runOperation("adjust_pipeline", { ...state.adjustState }, "Live Adjust", {
        sourceUrl: state.adjustBaseUrl,
        previewOnly: true,
        silent: true,
        seq,
      });
    }, 200);
  }

  function renderModuleControls() {
    const c = el.moduleControls;
    const m = state.activeModule;

    if (m === "adjust") {
      const a = state.adjustState;
      c.innerHTML = `
        <div class="panel-card">
          <div class="card-title-row"><span>Light &amp; Tone</span><button id="btnAdjAuto" class="btn btn-sm">Auto WB</button></div>
          ${sliderRowHtml("adj_exp", "Exposure (EV)", -3, 3, 0.05, a.exposure, (v) => v.toFixed(2))}
          ${sliderRowHtml("adj_bri", "Brightness", -120, 120, 1, a.brightness)}
          ${sliderRowHtml("adj_con", "Contrast", 0.2, 2.5, 0.02, a.contrast, (v) => v.toFixed(2))}
          ${sliderRowHtml("adj_hi", "Highlights", -1, 1, 0.02, a.highlights, (v) => Math.round(v * 100) + "%")}
          ${sliderRowHtml("adj_sh", "Shadows", -1, 1, 0.02, a.shadows, (v) => Math.round(v * 100) + "%")}
          ${sliderRowHtml("adj_wh", "Whites", -100, 100, 1, a.whites)}
          ${sliderRowHtml("adj_bl", "Blacks", -100, 100, 1, a.blacks)}
        </div>
        <div class="panel-card">
          <div class="card-title">Color &amp; Detail</div>
          ${sliderRowHtml("adj_temp", "Temperature", -100, 100, 1, a.temperature)}
          ${sliderRowHtml("adj_tint", "Tint", -100, 100, 1, a.tint)}
          ${sliderRowHtml("adj_sat", "Saturation", 0, 2.5, 0.02, a.saturation, (v) => v.toFixed(2))}
          ${sliderRowHtml("adj_vib", "Vibrance", -1, 1.5, 0.02, a.vibrance, (v) => v.toFixed(2))}
          ${sliderRowHtml("adj_sharp", "Sharpness", 0, 3, 0.05, a.sharpness, (v) => v.toFixed(2))}
        </div>
        <div class="panel-card">
          <div class="card-title">HSL Selective Color</div>
          <label class="field">Target Range
            <select id="adj_hsl_target">${HSL_COLORS.map((col) => `<option ${a.hsl_target === col ? "selected" : ""}>${col}</option>`).join("")}</select>
          </label>
          ${sliderRowHtml("adj_hsl_hue", "Hue Shift", -90, 90, 1, a.hsl_hue, (v) => v + "°")}
          ${sliderRowHtml("adj_hsl_sat", "Saturation Scale", 0, 2.5, 0.05, a.hsl_sat, (v) => v.toFixed(2))}
          ${sliderRowHtml("adj_hsl_lum", "Luminance Shift", -80, 80, 1, a.hsl_lum)}
        </div>
        <div class="panel-card">
          <div class="card-title">Tone Curve Presets</div>
          <div class="btn-grid-3">
            <button class="btn btn-sm" data-curve="s_curve">S-Curve</button>
            <button class="btn btn-sm" data-curve="high_contrast">Punch</button>
            <button class="btn btn-sm" data-curve="fade">Fade</button>
            <button class="btn btn-sm" data-curve="brighten">Lift</button>
            <button class="btn btn-sm" data-curve="darken">Deep</button>
            <button class="btn btn-sm" data-curve="linear">Linear</button>
          </div>
        </div>
        <div class="btn-grid">
          <button id="btnAdjReset" class="btn btn-ghost">Reset Sliders</button>
          <button id="btnAdjCommit" class="btn btn-primary">Apply Adjustments</button>
        </div>
      `;

      const map = [
        ["adj_exp", "exposure", (v) => v.toFixed(2)],
        ["adj_bri", "brightness", (v) => v],
        ["adj_con", "contrast", (v) => v.toFixed(2)],
        ["adj_hi", "highlights", (v) => Math.round(v * 100) + "%"],
        ["adj_sh", "shadows", (v) => Math.round(v * 100) + "%"],
        ["adj_wh", "whites", (v) => v],
        ["adj_bl", "blacks", (v) => v],
        ["adj_temp", "temperature", (v) => v],
        ["adj_tint", "tint", (v) => v],
        ["adj_sat", "saturation", (v) => v.toFixed(2)],
        ["adj_vib", "vibrance", (v) => v.toFixed(2)],
        ["adj_sharp", "sharpness", (v) => v.toFixed(2)],
        ["adj_hsl_hue", "hsl_hue", (v) => v + "°"],
        ["adj_hsl_sat", "hsl_sat", (v) => v.toFixed(2)],
        ["adj_hsl_lum", "hsl_lum", (v) => v],
      ];
      map.forEach(([id, key, fmt]) => {
        bindSlider(id, fmt, (v) => {
          state.adjustState[key] = v;
          scheduleAdjustPreview();
        });
      });
      $("adj_hsl_target").onchange = (ev) => {
        state.adjustState.hsl_target = ev.target.value;
        scheduleAdjustPreview();
      };
      $("btnAdjAuto").onclick = () => runOperation("auto_white_balance", {}, "Auto White Balance");
      $("btnAdjReset").onclick = async () => {
        const base = state.adjustBaseUrl;
        resetAdjustState();
        if (base && hasImage()) {
          const imgObj = await loadHtmlImage(base);
          state.currentUrl = base;
          state.currImageObj = imgObj;
          renderCanvas();
          refreshAnalysis(base);
        }
        renderModuleControls();
      };
      $("btnAdjCommit").onclick = async () => {
        if (!requireImage()) return;
        if (!isAdjustDirty()) return toast("Move a slider first to preview adjustments.", "info");
        const src = state.adjustBaseUrl || state.currentUrl;
        const params = { ...state.adjustState };
        await runOperation("adjust_pipeline", params, "Adjustments", { sourceUrl: src });
        renderModuleControls();
      };
      c.querySelectorAll("[data-curve]").forEach((btn) => {
        btn.onclick = () => runOperation("tone_curve", { preset: btn.dataset.curve }, `Tone Curve: ${btn.textContent}`);
      });
    } else if (m === "presets") {
      c.innerHTML = `
        <div class="panel-card">
          <div class="card-title">One-Click Enhancement</div>
          <button id="btnAutoEnh" class="btn btn-primary full-width">Auto Enhance (WB + CLAHE + Sat)</button>
        </div>
        <div class="panel-card">
          <div class="card-title">Photo Presets (13)</div>
          ${sliderRowHtml("preset_int", "Preset Intensity", 0.1, 1, 0.05, 1, (v) => Math.round(v * 100) + "%")}
          <div class="preset-grid">
            ${PRESETS.map((p) => `<button class="btn btn-sm" data-preset="${p}">${p}</button>`).join("")}
          </div>
        </div>
        <div class="panel-card">
          <div class="card-title">Vignette</div>
          ${sliderRowHtml("vig_int", "Intensity", 0, 1, 0.05, 0.55, (v) => Math.round(v * 100) + "%")}
          ${sliderRowHtml("vig_rad", "Radius", 0.1, 1.2, 0.05, 0.75, (v) => v.toFixed(2))}
          ${sliderRowHtml("vig_fea", "Feather", 0.1, 1, 0.05, 0.5, (v) => v.toFixed(2))}
          <button id="btnVig" class="btn full-width">Apply Vignette</button>
        </div>
      `;
      bindSlider("preset_int", (v) => Math.round(v * 100) + "%");
      bindSlider("vig_int", (v) => Math.round(v * 100) + "%");
      bindSlider("vig_rad", (v) => v.toFixed(2));
      bindSlider("vig_fea", (v) => v.toFixed(2));
      $("btnAutoEnh").onclick = () => runOperation("auto_enhance", {}, "Auto Enhance");
      c.querySelectorAll("[data-preset]").forEach((b) => {
        b.onclick = () =>
          runOperation("preset", { preset_name: b.dataset.preset, intensity: Number($("preset_int").value) }, `Preset: ${b.dataset.preset}`);
      });
      $("btnVig").onclick = () =>
        runOperation("vignette", {
          intensity: Number($("vig_int").value),
          radius: Number($("vig_rad").value),
          feather: Number($("vig_fea").value),
        }, "Vignette");
    } else if (m === "enhance") {
      c.innerHTML = `
        <div class="panel-card">
          <div class="card-title">Intensity Transformations</div>
          <div class="formula-box">s = L - 1 - r &nbsp;|&nbsp; s = c·log(1+r) &nbsp;|&nbsp; s = c·r^γ</div>
          <div class="btn-grid">
            <button id="btnNeg" class="btn">Negative</button>
            <button id="btnLog" class="btn">Log Transform</button>
          </div>
          <div style="margin-top:10px">
            ${sliderRowHtml("enh_gamma", "Gamma (γ)", 0.2, 4, 0.05, 1.5, (v) => v.toFixed(2))}
            <button id="btnGamma" class="btn full-width">Apply Gamma</button>
          </div>
        </div>
        <div class="panel-card">
          <div class="card-title">Histogram Equalization</div>
          <button id="btnEq" class="btn btn-primary full-width">Equalize Histogram</button>
          <p class="muted" style="font-size:11px;margin:8px 0 0">Open the Histogram tab to inspect n<sub>k</sub>, p(r), CDF, and mapped intensity table.</p>
        </div>
        <div class="panel-card">
          <div class="card-title">Color Space Conversion</div>
          <div class="btn-grid">
            <button class="btn btn-sm" data-cs="RGB">RGB</button>
            <button class="btn btn-sm" data-cs="Grayscale">Grayscale</button>
            <button class="btn btn-sm" data-cs="HSV">HSV</button>
            <button class="btn btn-sm" data-cs="LAB">LAB</button>
          </div>
        </div>
      `;
      bindSlider("enh_gamma", (v) => v.toFixed(2));
      $("btnNeg").onclick = () => runOperation("negative", {}, "Image Negative");
      $("btnLog").onclick = () => runOperation("log_transform", {}, "Log Transform");
      $("btnGamma").onclick = () => runOperation("gamma_transform", { gamma: Number($("enh_gamma").value) }, `Gamma (${$("enh_gamma").value})`);
      $("btnEq").onclick = () => runOperation("equalize_histogram", {}, "Histogram Equalization");
      c.querySelectorAll("[data-cs]").forEach((b) => {
        b.onclick = () => runOperation("color_space", { color_space: b.dataset.cs }, `Color Space: ${b.dataset.cs}`);
      });
    } else if (m === "geometry") {
      const cw = hasImage() ? state.currImageObj.width : 800;
      const ch = hasImage() ? state.currImageObj.height : 600;
      c.innerHTML = `
        <div class="panel-card">
          <div class="card-title">Rotate &amp; Flip</div>
          <div class="btn-grid-3" style="margin-bottom:8px">
            <button class="btn btn-sm" data-rot="-90">-90°</button>
            <button class="btn btn-sm" data-rot="90">+90°</button>
            <button class="btn btn-sm" data-rot="180">180°</button>
          </div>
          ${sliderRowHtml("geo_angle", "Custom Angle", -180, 180, 1, 15, (v) => v + "°")}
          <button id="btnRotCustom" class="btn full-width" style="margin-bottom:8px">Rotate Custom Angle</button>
          <div class="btn-grid-3">
            <button class="btn btn-sm" data-flip="horizontal">Flip H</button>
            <button class="btn btn-sm" data-flip="vertical">Flip V</button>
            <button class="btn btn-sm" data-flip="both">Flip Both</button>
          </div>
        </div>
        <div class="panel-card">
          <div class="card-title">Resize &amp; Interpolation</div>
          <div class="field-row">
            <label class="field">Width <input id="geo_w" type="number" min="16" max="3000" value="${cw}"/></label>
            <label class="field">Height <input id="geo_h" type="number" min="16" max="3000" value="${ch}"/></label>
          </div>
          <label class="field">Method
            <select id="geo_method">
              <option value="nearest">Nearest Neighbor</option>
              <option value="bilinear" selected>Bilinear</option>
              <option value="bicubic">Bicubic</option>
            </select>
          </label>
          <button id="btnResize" class="btn btn-primary full-width">Resize Image</button>
        </div>
        <div class="panel-card">
          <div class="card-title">Sampling &amp; Quantization</div>
          ${sliderRowHtml("geo_samp", "Subsample Factor", 2, 8, 1, 2, (v) => `÷${v}`)}
          <button id="btnSample" class="btn full-width" style="margin-bottom:10px">Reduce Spatial Sampling</button>
          ${sliderRowHtml("geo_quant", "Gray Levels (L)", 2, 64, 1, 4)}
          <button id="btnQuant" class="btn full-width">Quantize Image</button>
        </div>
      `;
      bindSlider("geo_angle", (v) => v + "°");
      bindSlider("geo_samp", (v) => `÷${v}`);
      bindSlider("geo_quant");
      c.querySelectorAll("[data-rot]").forEach((b) => {
        b.onclick = () => runOperation("rotate", { angle: Number(b.dataset.rot) }, `Rotate ${b.dataset.rot}°`, { fitOnSizeChange: true });
      });
      $("btnRotCustom").onclick = () => runOperation("rotate", { angle: Number($("geo_angle").value) }, `Rotate ${$("geo_angle").value}°`, { fitOnSizeChange: true });
      c.querySelectorAll("[data-flip]").forEach((b) => {
        b.onclick = () => runOperation("flip", { direction: b.dataset.flip }, `Flip ${b.dataset.flip}`);
      });
      $("btnResize").onclick = () =>
        runOperation("resize", { width: Number($("geo_w").value), height: Number($("geo_h").value), method: $("geo_method").value }, `Resize (${$("geo_method").value})`, { fitOnSizeChange: true });
      $("btnSample").onclick = () => runOperation("reduce_sampling", { factor: Number($("geo_samp").value) }, `Subsample ÷${$("geo_samp").value}`, { fitOnSizeChange: true });
      $("btnQuant").onclick = () => runOperation("quantize", { levels: Number($("geo_quant").value) }, `Quantize (${$("geo_quant").value} levels)`);
    } else if (m === "filters") {
      c.innerHTML = `
        <div class="panel-card">
          <div class="card-title">Spatial Filters</div>
          <div class="field-row">
            <label class="field">Kernel Size
              <select id="flt_size"><option>3</option><option>5</option><option>7</option><option>9</option></select>
            </label>
            <label class="field">Padding
              <select id="flt_pad"><option value="replicate">Replicate</option><option value="zero">Zero</option></select>
            </label>
          </div>
          <div class="btn-grid">
            <button class="btn btn-sm" data-flt="mean_filter">Mean Filter</button>
            <button class="btn btn-sm" data-flt="gaussian_filter">Gaussian Filter</button>
            <button class="btn btn-sm" data-flt="median_filter">Median Filter</button>
            <button class="btn btn-sm" id="btnSharpen">Sharpen (Lap.)</button>
          </div>
          <button id="btnSPNoise" class="btn btn-sm full-width" style="margin-top:6px">Add Salt &amp; Pepper Noise (4%)</button>
        </div>
        <div class="panel-card">
          <div class="card-title">Custom 3&times;3 Kernel</div>
          <p class="muted" style="font-size:11px;margin:0 0 6px">Convolution rotates the kernel 180° automatically.</p>
          <div class="matrix-grid">
            <input id="k0" type="number" step="0.5" value="0"/><input id="k1" type="number" step="0.5" value="-1"/><input id="k2" type="number" step="0.5" value="0"/>
            <input id="k3" type="number" step="0.5" value="-1"/><input id="k4" type="number" step="0.5" value="5"/><input id="k5" type="number" step="0.5" value="-1"/>
            <input id="k6" type="number" step="0.5" value="0"/><input id="k7" type="number" step="0.5" value="-1"/><input id="k8" type="number" step="0.5" value="0"/>
          </div>
          <div class="btn-grid">
            <button id="btnCorr" class="btn btn-sm">Correlation</button>
            <button id="btnConv" class="btn btn-sm btn-primary">Convolution</button>
          </div>
        </div>
        <div class="panel-card">
          <div class="card-title">Detail &amp; Noise Reduction</div>
          ${sliderRowHtml("usm_amt", "Unsharp Amount", 0.2, 3, 0.1, 1.2, (v) => v.toFixed(1))}
          ${sliderRowHtml("usm_rad", "Radius", 0.5, 5, 0.1, 1.2, (v) => v.toFixed(1))}
          <button id="btnUSM" class="btn btn-sm full-width" style="margin-bottom:10px">Apply Unsharp Mask</button>
          ${sliderRowHtml("nr_lum", "Luminance Denoise", 1, 25, 1, 10)}
          ${sliderRowHtml("nr_col", "Color Denoise", 1, 25, 1, 10)}
          <button id="btnNR" class="btn btn-sm full-width">Reduce Noise (NLM)</button>
        </div>
      `;
      bindSlider("usm_amt", (v) => v.toFixed(1));
      bindSlider("usm_rad", (v) => v.toFixed(1));
      bindSlider("nr_lum");
      bindSlider("nr_col");
      c.querySelectorAll("[data-flt]").forEach((b) => {
        b.onclick = () =>
          runOperation(b.dataset.flt, { size: Number($("flt_size").value), border: $("flt_pad").value }, `${b.textContent} (${$("flt_size").value}×${$("flt_size").value})`);
      });
      $("btnSharpen").onclick = () => runOperation("sharpen", { strength: 1.0 }, "Laplacian Sharpen");
      $("btnSPNoise").onclick = () => runOperation("salt_and_pepper", { salt_prob: 0.02, pepper_prob: 0.02 }, "Salt & Pepper Noise");
      const getK = () => [
        [Number($("k0").value), Number($("k1").value), Number($("k2").value)],
        [Number($("k3").value), Number($("k4").value), Number($("k5").value)],
        [Number($("k6").value), Number($("k7").value), Number($("k8").value)],
      ];
      $("btnCorr").onclick = () => runOperation("custom_correlation", { kernel: getK(), border: $("flt_pad").value }, "Custom Correlation");
      $("btnConv").onclick = () => runOperation("custom_convolution", { kernel: getK(), border: $("flt_pad").value }, "Custom Convolution");
      $("btnUSM").onclick = () => runOperation("unsharp_mask", { amount: Number($("usm_amt").value), radius: Number($("usm_rad").value) }, "Unsharp Mask");
      $("btnNR").onclick = () => runOperation("reduce_noise", { luminance_strength: Number($("nr_lum").value), color_strength: Number($("nr_col").value) }, "Noise Reduction (NLM)");
    } else if (m === "cv") {
      c.innerHTML = `
        <div class="panel-card">
          <div class="card-title">Thresholding</div>
          ${sliderRowHtml("cv_thresh", "Threshold (T)", 0, 255, 1, 127)}
          <div class="btn-grid">
            <button id="btnThrG" class="btn btn-sm">Global</button>
            <button id="btnThrI" class="btn btn-sm">Inverse</button>
            <button id="btnThrO" class="btn btn-sm">Otsu Auto</button>
            <button id="btnThrA" class="btn btn-sm">Adaptive</button>
          </div>
        </div>
        <div class="panel-card">
          <div class="card-title">Edges &amp; Corners</div>
          ${sliderRowHtml("cv_c1", "Canny Low", 10, 200, 5, 50)}
          ${sliderRowHtml("cv_c2", "Canny High", 30, 300, 5, 150)}
          <div class="btn-grid-3">
            <button id="btnSobel" class="btn btn-sm">Sobel</button>
            <button id="btnCanny" class="btn btn-sm">Canny</button>
            <button id="btnCorner" class="btn btn-sm">Corners</button>
          </div>
        </div>
        <div class="panel-card">
          <div class="card-title">Morphology</div>
          <div class="btn-grid">
            <button id="btnErode" class="btn btn-sm">Erode (3×3)</button>
            <button id="btnDilate" class="btn btn-sm">Dilate (3×3)</button>
          </div>
        </div>
        <div class="panel-card">
          <div class="card-title">Segmentation &amp; Counting</div>
          ${sliderRowHtml("cv_k", "K-Means Clusters", 2, 10, 1, 3)}
          <div class="btn-grid">
            <button id="btnKmeans" class="btn btn-sm">K-Means</button>
            <button id="btnWater" class="btn btn-sm">Watershed</button>
          </div>
          <button id="btnCount" class="btn btn-primary full-width" style="margin-top:8px">Count Objects (Contours)</button>
        </div>
      `;
      bindSlider("cv_thresh");
      bindSlider("cv_c1");
      bindSlider("cv_c2");
      bindSlider("cv_k");
      $("btnThrG").onclick = () => runOperation("global_threshold", { thresh: Number($("cv_thresh").value) }, "Global Threshold");
      $("btnThrI").onclick = () => runOperation("inverse_threshold", { thresh: Number($("cv_thresh").value) }, "Inverse Threshold");
      $("btnThrO").onclick = () => runOperation("otsu_threshold", {}, "Otsu Threshold");
      $("btnThrA").onclick = () => runOperation("adaptive_threshold", { block_size: 11, c: 2 }, "Adaptive Threshold");
      $("btnSobel").onclick = () => runOperation("sobel_edges", { ksize: 3 }, "Sobel Edges");
      $("btnCanny").onclick = () => runOperation("canny_edges", { low_threshold: Number($("cv_c1").value), high_threshold: Number($("cv_c2").value) }, "Canny Edges");
      $("btnCorner").onclick = () => runOperation("shi_tomasi_corners", { max_corners: 60 }, "Shi-Tomasi Corners");
      $("btnErode").onclick = () => runOperation("erode", { kernel_size: 3, iterations: 1 }, "Erosion");
      $("btnDilate").onclick = () => runOperation("dilate", { kernel_size: 3, iterations: 1 }, "Dilation");
      $("btnKmeans").onclick = () => runOperation("kmeans", { k: Number($("cv_k").value) }, `K-Means (k=${$("cv_k").value})`);
      $("btnWater").onclick = () => runOperation("watershed", {}, "Watershed Segmentation");
      $("btnCount").onclick = () => runOperation("count_objects", {}, "Contour Object Count");
    } else if (m === "frequency") {
      c.innerHTML = `
        <div class="panel-card">
          <div class="card-title">2D DFT Spectrum</div>
          <div class="formula-box">F(u,v) = &Sigma;&Sigma; f(x,y) · e<sup>-j2&pi;(ux/M + vy/N)</sup></div>
          <div class="btn-grid">
            <button id="btnMag" class="btn btn-sm">Magnitude</button>
            <button id="btnPhase" class="btn btn-sm">Phase</button>
          </div>
        </div>
        <div class="panel-card">
          <div class="card-title">Frequency-Domain Filters</div>
          ${sliderRowHtml("fq_d0", "Cutoff (D₀)", 5, 220, 5, 50)}
          ${sliderRowHtml("fq_ord", "Butterworth Order (n)", 1, 8, 1, 4)}
          ${sliderRowHtml("fq_thr", "HPF Threshold", 0, 255, 1, 127)}
          <label class="check-row"><input id="fq_mask" type="checkbox" checked/> Save mask H(u,v) to Info tab</label>
          <div class="btn-grid">
            <button id="btnILPF" class="btn btn-sm">Ideal LPF</button>
            <button id="btnIHPF" class="btn btn-sm">Ideal HPF</button>
            <button id="btnBHPF" class="btn btn-sm">Butterworth HPF</button>
            <button id="btnGHPF" class="btn btn-sm">Gaussian HPF</button>
          </div>
          <button id="btnHPFThr" class="btn btn-primary full-width" style="margin-top:8px">BHPF + Threshold</button>
        </div>
      `;
      bindSlider("fq_d0");
      bindSlider("fq_ord");
      bindSlider("fq_thr");
      $("btnMag").onclick = () => runOperation("magnitude_spectrum", {}, "Magnitude Spectrum");
      $("btnPhase").onclick = () => runOperation("phase_spectrum", {}, "Phase Spectrum");
      const maskOpt = () => $("fq_mask").checked;
      $("btnILPF").onclick = () => runOperation("ilpf", { cutoff: Number($("fq_d0").value), return_mask: maskOpt() }, `ILPF (D₀=${$("fq_d0").value})`);
      $("btnIHPF").onclick = () => runOperation("ihpf", { cutoff: Number($("fq_d0").value), return_mask: maskOpt() }, `IHPF (D₀=${$("fq_d0").value})`);
      $("btnBHPF").onclick = () => runOperation("bhpf", { cutoff: Number($("fq_d0").value), order: Number($("fq_ord").value), return_mask: maskOpt() }, `BHPF (D₀=${$("fq_d0").value}, n=${$("fq_ord").value})`);
      $("btnGHPF").onclick = () => runOperation("ghpf", { cutoff: Number($("fq_d0").value), return_mask: maskOpt() }, `GHPF (D₀=${$("fq_d0").value})`);
      $("btnHPFThr").onclick = () => runOperation("highpass_threshold", { cutoff: Number($("fq_d0").value), order: Number($("fq_ord").value), threshold: Number($("fq_thr").value), return_mask: maskOpt() }, "BHPF + Threshold");
    } else if (m === "restoration") {
      c.innerHTML = `
        <div class="panel-card">
          <div class="card-title">Chapter 5 Noise Models</div>
          ${sliderRowHtml("rs_sig", "Gaussian σ", 1, 60, 1, 20)}
          <div class="btn-grid">
            <button id="btnNGauss" class="btn btn-sm">Gaussian</button>
            <button id="btnNUnif" class="btn btn-sm">Uniform</button>
            <button id="btnNSpeck" class="btn btn-sm">Speckle</button>
            <button id="btnNImp" class="btn btn-sm">Salt &amp; Pepper</button>
          </div>
          <button id="btnNRand" class="btn btn-sm full-width" style="margin-top:6px">Random-Valued Impulse (5%)</button>
        </div>
        <div class="panel-card">
          <div class="card-title">Spatial Restoration Filters</div>
          <p class="muted" style="font-size:11px;margin:0 0 8px">Manual NumPy loops auto-scale preview to 280px max edge for fast cloud execution. Check Info tab for MSE &amp; SNR.</p>
          ${sliderRowHtml("rs_size", "Window Size", 3, 5, 2, 3, (v) => `${v}×${v}`)}
          ${sliderRowHtml("rs_q", "Contraharmonic Q", -3, 3, 0.5, 1.5, (v) => v.toFixed(1))}
          <div class="btn-grid">
            <button id="btnAMean" class="btn btn-sm">Arithmetic Mean</button>
            <button id="btnGMean" class="btn btn-sm">Geometric Mean</button>
            <button id="btnHMean" class="btn btn-sm">Harmonic Mean</button>
            <button id="btnCHMean" class="btn btn-sm">Contraharmonic</button>
          </div>
          <button id="btnMGauss" class="btn btn-sm full-width" style="margin-top:6px">Manual Gaussian Blur</button>
        </div>
      `;
      bindSlider("rs_sig");
      bindSlider("rs_size", (v) => `${v}×${v}`);
      bindSlider("rs_q", (v) => v.toFixed(1));
      $("btnNGauss").onclick = () => runOperation("gaussian_noise", { mean: 0, sigma: Number($("rs_sig").value) }, "Gaussian Noise");
      $("btnNUnif").onclick = () => runOperation("uniform_noise", { low: -25, high: 25 }, "Uniform Noise");
      $("btnNSpeck").onclick = () => runOperation("speckle_noise", { sigma: 0.15 }, "Speckle Noise");
      $("btnNImp").onclick = () => runOperation("impulse_noise", { p: 0.03, q: 0.03 }, "Impulse Noise (S&P)");
      $("btnNRand").onclick = () => runOperation("random_impulse_noise", { prob: 0.05 }, "Random Impulse Noise");
      $("btnAMean").onclick = () => runOperation("arithmetic_mean", { size: Number($("rs_size").value) }, "Arithmetic Mean Restore", { fitOnSizeChange: true });
      $("btnGMean").onclick = () => runOperation("geometric_mean", { size: Number($("rs_size").value) }, "Geometric Mean Restore", { fitOnSizeChange: true });
      $("btnHMean").onclick = () => runOperation("harmonic_mean", { size: Number($("rs_size").value) }, "Harmonic Mean Restore", { fitOnSizeChange: true });
      $("btnCHMean").onclick = () => runOperation("contraharmonic_mean", { size: Number($("rs_size").value), q: Number($("rs_q").value) }, `Contraharmonic (Q=${$("rs_q").value})`, { fitOnSizeChange: true });
      $("btnMGauss").onclick = () => runOperation("manual_gaussian_blur", { size: Number($("rs_size").value), sigma: 1.0 }, "Manual Gaussian Blur", { fitOnSizeChange: true });
    }
  }

  function selectModule(mod) {
    if (mod === "learning") {
      openLearningLab();
      return;
    }
    if (state.activeModule === "adjust" && mod !== "adjust" && isAdjustDirty() && !state.isBusy) {
      // Revert uncommitted live preview when leaving Adjust so history stays clean
      if (state.adjustBaseUrl) {
        const base = state.adjustBaseUrl;
        resetAdjustState();
        loadHtmlImage(base).then((obj) => {
          state.currentUrl = base;
          state.currImageObj = obj;
          renderCanvas();
        });
      } else {
        resetAdjustState();
      }
      toast("Exited Adjust without applying — click Apply Adjustments to keep edits.", "info");
    }
    el.learningOverlay.classList.add("hidden");
    state.activeModule = mod;
    document.querySelectorAll(".module-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.module === mod);
    });
    renderModuleControls();
    switchTab("controls");
  }

  function switchTab(tab) {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
    document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === `pane-${tab}`));
    if (tab === "histogram") renderHistogram();
    if (tab === "properties") renderProperties();
    if (tab === "history") renderHistory();
  }

  // -------------------------------------------------------------------------
  // Learning Lab Overlay
  // -------------------------------------------------------------------------

  async function openLearningLab() {
    el.learningOverlay.classList.remove("hidden");
    document.querySelectorAll(".module-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.module === "learning");
    });
    if (!state.curriculum) {
      try {
        state.curriculum = await apiJson("/studio-api/curriculum", null, "GET");
      } catch {
        state.curriculum = { chapters: [] };
      }
    }

    const coreCards = [
      {
        tag: "Chapter 1–2 · Foundations",
        title: "Sampling, Quantization & Bit Depth",
        formula: "L = 2^k  |  File ≈ M × N × k bits",
        desc: "Spatial sampling lowers resolution (M×N), while gray-level quantization reduces intensity levels L. Inspect live properties in the Info tab.",
        target: "geometry",
      },
      {
        tag: "Chapter 3 · Point Ops",
        title: "Negative, Log & Power-Law (Gamma)",
        formula: "s = L - 1 - r  |  s = c·log(1+r)  |  s = c·r^γ",
        desc: "Negative inverts dark/bright tones; Log expands dark pixels; Gamma < 1 brightens shadows while Gamma > 1 darkens highlights.",
        target: "enhance",
      },
      {
        tag: "Chapter 3 · Histogram",
        title: "Histogram Equalization & CDF Mapping",
        formula: "p(r_k) = n_k / MN   |   s_k = round((L - 1) · Σ p(r_j))",
        desc: "Spreads pixel intensities across [0, 255] using the Cumulative Distribution Function (CDF) to maximize global contrast.",
        target: "enhance",
      },
      {
        tag: "Chapter 3 · Spatial Filters",
        title: "Correlation vs 180° Rotated Convolution",
        formula: "g(x,y) = Σ Σ w(s,t)·f(x±s, y±t)",
        desc: "Convolution rotates the spatial kernel by 180° before sliding across the image with zero or replicate border padding.",
        target: "filters",
      },
      {
        tag: "Chapter 4 · Euler & Impulse",
        title: "Euler's Identity & Impulse Sifting",
        formula: "e^0 = cos(0) + i sin(0) = 1   |   e^(iπ) = -1   |   DFT{δ[n]} = const",
        desc: "Sinusoidal basis functions represent spatial frequencies; a constant impulse DFT shows δ[n] contains all frequencies equally.",
        target: "frequency",
      },
      {
        tag: "Chapter 4 · Frequency Filters",
        title: "ILPF, IHPF, BHPF & GHPF",
        formula: "BHPF: H(u,v) = 1 / (1 + (D₀ / D(u,v))^(2n))",
        desc: "Low frequencies encode smooth regions & overall shape; high frequencies encode edges & fine detail. Multiply F(u,v)·H(u,v) and invert.",
        target: "frequency",
      },
      {
        tag: "Chapter 5 · Quality Metrics",
        title: "MSE & Signal-to-Noise Ratio (SNR)",
        formula: "MSE = (1/MN) Σ (I - Î)²   |   SNR = 10·log₁₀(P_signal / MSE) dB",
        desc: "Lower MSE and higher SNR indicate faithful restoration closer to the original reference image.",
        target: "restoration",
      },
    ];

    const regCards = [];
    (state.curriculum.chapters || []).forEach((ch) => {
      (ch.topics || []).forEach((tp) => {
        regCards.push({
          tag: `Chapter ${ch.chapter} · Sec ${tp.section}`,
          title: tp.topic,
          formula: (tp.subtopics || []).join(" · "),
          desc: `Mapped module: ${tp.module}`,
          target: ch.chapter === 4 ? "frequency" : "restoration",
        });
      });
    });

    el.learningContent.innerHTML = [...coreCards, ...regCards]
      .map(
        (card) => `
          <article class="learn-card">
            <span class="ch-tag">${card.tag}</span>
            <h3>${card.title}</h3>
            <div class="formula-box">${card.formula}</div>
            <p>${card.desc}</p>
            <button class="btn btn-sm" data-jump="${card.target}" style="align-self:flex-start;margin-top:auto">Try in Lab &rarr;</button>
          </article>
        `
      )
      .join("");
    el.learningContent.querySelectorAll("[data-jump]").forEach((b) => {
      b.onclick = () => selectModule(b.dataset.jump);
    });
  }

  // -------------------------------------------------------------------------
  // Export Modal (Instant Client-Side Encoding + Live Size Estimation)
  // -------------------------------------------------------------------------

  function updateExportEstimate() {
    if (!hasImage()) return;
    const fmt = el.exportFormat.value;
    el.exportQualityRow.classList.toggle("hidden", fmt !== "jpeg");
    const q = Number(el.exportQuality.value);
    el.exportQualityVal.textContent = q;
    const w = Math.max(1, Math.min(3000, Number(el.exportWidth.value) || state.currImageObj.width));
    const h = Math.max(1, Math.min(3000, Number(el.exportHeight.value) || state.currImageObj.height));
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const ctx = c.getContext("2d");
    if (fmt === "jpeg") {
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, w, h);
    }
    ctx.drawImage(state.currImageObj, 0, 0, w, h);
    const mime = fmt === "jpeg" ? "image/jpeg" : fmt === "bmp" ? "image/bmp" : "image/png";
    const url = c.toDataURL(mime, q / 100);
    el.expOrigSize.textContent = formatBytes(state.originalBytes);
    el.expEstSize.textContent = formatBytes(dataUrlBytes(url));
  }

  el.btnExport.onclick = () => {
    if (!requireImage()) return;
    el.exportWidth.value = state.currImageObj.width;
    el.exportHeight.value = state.currImageObj.height;
    el.exportModal.classList.remove("hidden");
    updateExportEstimate();
  };
  el.exportFormat.onchange = updateExportEstimate;
  el.exportQuality.oninput = updateExportEstimate;
  el.exportWidth.onchange = updateExportEstimate;
  el.exportHeight.onchange = updateExportEstimate;
  el.btnExportCancel.onclick = () => el.exportModal.classList.add("hidden");

  el.btnExportDownload.onclick = async () => {
    if (!hasImage()) return;
    const fmt = el.exportFormat.value;
    const q = Number(el.exportQuality.value);
    const w = Math.max(1, Math.min(3000, Number(el.exportWidth.value) || state.currImageObj.width));
    const h = Math.max(1, Math.min(3000, Number(el.exportHeight.value) || state.currImageObj.height));

    let downloadUrl;
    if (fmt === "bmp") {
      setBusy(true, "Encoding BMP…");
      try {
        const res = await apiJson("/studio-api/export", { image: state.currentUrl, format: "bmp", width: w, height: h });
        downloadUrl = res.image;
      } catch (err) {
        setBusy(false);
        return toast(err.message, "error");
      }
      setBusy(false);
    } else {
      const c = document.createElement("canvas");
      c.width = w;
      c.height = h;
      const ctx = c.getContext("2d");
      if (fmt === "jpeg") {
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, w, h);
      }
      ctx.drawImage(state.currImageObj, 0, 0, w, h);
      downloadUrl = fmt === "jpeg" ? c.toDataURL("image/jpeg", q / 100) : c.toDataURL("image/png");
    }

    const a = document.createElement("a");
    a.href = downloadUrl;
    a.download = `miniphotoshop_${Date.now()}.${fmt === "jpeg" ? "jpg" : fmt}`;
    a.click();
    el.exportModal.classList.add("hidden");
    toast(`Exported ${fmt.toUpperCase()} (${w}×${h})`, "success");
  };

  el.btnExportHist.onclick = () => {
    if (!state.histogram) return;
    const a = document.createElement("a");
    a.href = el.histCanvas.toDataURL("image/png");
    a.download = `histogram_${Date.now()}.png`;
    a.click();
    toast("Histogram PNG downloaded.", "success");
  };

  // -------------------------------------------------------------------------
  // New Blank Canvas Modal
  // -------------------------------------------------------------------------

  el.btnNew.onclick = () => el.newModal.classList.remove("hidden");
  el.btnNewCancel.onclick = () => el.newModal.classList.add("hidden");
  el.btnNewCreate.onclick = async () => {
    const w = Math.max(16, Math.min(2000, Number(el.newWidth.value) || 800));
    const h = Math.max(16, Math.min(2000, Number(el.newHeight.value) || 600));
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const ctx = c.getContext("2d");
    ctx.fillStyle = el.newBgColor.value;
    ctx.fillRect(0, 0, w, h);
    el.newModal.classList.add("hidden");
    const url = c.toDataURL("image/png");
    await setInitialImage(url, dataUrlBytes(url), `blank_${w}x${h}.png`);
  };

  // -------------------------------------------------------------------------
  // Top Toolbar, Tabs & Keyboard Wiring
  // -------------------------------------------------------------------------

  el.btnOpen.onclick = () => el.fileInput.click();
  el.btnEmptyOpen.onclick = () => el.fileInput.click();
  el.btnDemoImage.onclick = generateSamplePhoto;
  el.fileInput.onchange = (e) => {
    const file = e.target.files && e.target.files[0];
    if (file) handleFileUpload(file);
    el.fileInput.value = "";
  };

  el.btnUndo.onclick = () => restoreHistoryIndex(state.historyIdx - 1);
  el.btnRedo.onclick = () => restoreHistoryIndex(state.historyIdx + 1);
  el.btnReset.onclick = () => restoreHistoryIndex(0);
  el.btnClearToOrig.onclick = () => restoreHistoryIndex(0);
  el.btnFit.onclick = fitToScreen;
  el.btnActual.onclick = () => { state.panX = 0; state.panY = 0; setZoom(1); };
  el.btnZoomIn.onclick = () => setZoom(state.zoom * 1.2);
  el.btnZoomOut.onclick = () => setZoom(state.zoom / 1.2);

  el.btnBeforeAfter.onclick = () => {
    if (!requireImage()) return;
    state.beforeAfter = !state.beforeAfter;
    if (state.beforeAfter) {
      state.splitMode = false;
      el.splitLine.classList.add("hidden");
      el.btnSplit.classList.remove("active");
    }
    el.btnBeforeAfter.classList.toggle("active", state.beforeAfter);
    renderCanvas();
  };

  el.btnSplit.onclick = () => {
    if (!requireImage()) return;
    state.splitMode = !state.splitMode;
    if (state.splitMode) {
      state.beforeAfter = false;
      el.btnBeforeAfter.classList.remove("active");
    }
    el.btnSplit.classList.toggle("active", state.splitMode);
    el.splitLine.classList.toggle("hidden", !state.splitMode);
    renderCanvas();
  };

  el.btnTheme.onclick = () => {
    const html = document.documentElement;
    const next = html.dataset.theme === "dark" ? "light" : "dark";
    html.dataset.theme = next;
    localStorage.setItem("mps_theme", next);
  };
  const savedTheme = localStorage.getItem("mps_theme");
  if (savedTheme === "light" || savedTheme === "dark") {
    document.documentElement.dataset.theme = savedTheme;
  }

  el.btnCloseLearning.onclick = () => selectModule(state.activeModule === "learning" ? "adjust" : state.activeModule);

  el.toolGrid.querySelectorAll(".tool-btn").forEach((b) => {
    b.onclick = () => selectTool(b.dataset.tool);
  });
  el.moduleNav.querySelectorAll(".module-btn").forEach((b) => {
    b.onclick = () => selectModule(b.dataset.module);
  });
  el.inspectorTabs.querySelectorAll(".tab-btn").forEach((b) => {
    b.onclick = () => switchTab(b.dataset.tab);
  });
  el.histModePills.querySelectorAll(".pill").forEach((b) => {
    b.onclick = () => {
      state.histMode = b.dataset.mode;
      el.histModePills.querySelectorAll(".pill").forEach((p) => p.classList.toggle("active", p === b));
      renderHistogram();
    };
  });

  window.addEventListener("resize", () => {
    if (hasImage()) fitToScreen();
  });

  window.addEventListener("keydown", (e) => {
    if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "o") {
      e.preventDefault();
      el.fileInput.click();
    } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !e.shiftKey) {
      e.preventDefault();
      restoreHistoryIndex(state.historyIdx - 1);
    } else if ((e.ctrlKey || e.metaKey) && (e.key.toLowerCase() === "y" || (e.shiftKey && e.key.toLowerCase() === "z"))) {
      e.preventDefault();
      restoreHistoryIndex(state.historyIdx + 1);
    } else if (e.key === "0") {
      fitToScreen();
    } else if (e.key === "1") {
      state.panX = 0; state.panY = 0; setZoom(1);
    } else if (e.key === "\\") {
      if (hasImage()) el.btnBeforeAfter.click();
    } else {
      const kMap = { v: "move", c: "crop", b: "brush", p: "pencil", e: "eraser", r: "shape", t: "text", i: "eyedropper" };
      if (kMap[e.key.toLowerCase()]) selectTool(kMap[e.key.toLowerCase()]);
    }
  });

  // Initial render
  renderModuleControls();
  renderToolOptions();
  updateActionButtons();
})();
