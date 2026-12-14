// analyze.js — Audio Analysis Page Logic

let audioPlots = {};
let currentPlot = "waveform";
let selectedFile = null;

document.addEventListener("DOMContentLoaded", () => {
    const uploadZone = document.getElementById("uploadZone");
    const audioFileInput = document.getElementById("audioFile");
    const analyzeBtn = document.getElementById("analyzeBtn");
    const filePreview = document.getElementById("filePreview");
    const loadingBar = document.getElementById("loadingBar");
    const plotTabs = document.querySelectorAll(".plot-tab");
    const featTableToggle = document.getElementById("featTableToggle");
    const featTableBody = document.getElementById("featTableBody");

    // ── Upload Zone Click ──
    uploadZone.addEventListener("click", () => audioFileInput.click());

    // ── Drag & Drop ──
    uploadZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        uploadZone.classList.add("drag-over");
    });
    uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("drag-over"));
    uploadZone.addEventListener("drop", (e) => {
        e.preventDefault();
        uploadZone.classList.remove("drag-over");
        const files = e.dataTransfer.files;
        if (files.length > 0) handleFile(files[0]);
    });

    // ── File Input Change ──
    audioFileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) handleFile(e.target.files[0]);
    });

    // ── Handle File Selection ──
    function handleFile(file) {
        selectedFile = file;
        document.getElementById("fileName").textContent = file.name;
        document.getElementById("fileSize").textContent = formatBytes(file.size);

        // Audio player
        const player = document.getElementById("audioPlayer");
        player.src = URL.createObjectURL(file);

        filePreview.classList.remove("hidden");
        analyzeBtn.classList.remove("hidden");
    }

    // ── Analyze Button ──
    analyzeBtn.addEventListener("click", () => {
        if (!selectedFile) return;
        analyzeAudio(selectedFile);
    });

    // ── Analyze Audio ──
    async function analyzeAudio(file) {
        analyzeBtn.classList.add("hidden");
        loadingBar.classList.remove("hidden");

        const formData = new FormData();
        formData.append("file", file);

        try {
            const res = await fetch("/api/upload", {
                method: "POST",
                body: formData,
            });

            const data = await res.json();

            if (!res.ok) {
                showError(data.error || "Analysis failed");
                return;
            }

            loadingBar.classList.add("hidden");
            renderResults(data);

        } catch (err) {
            showError("Network error: " + err.message);
        } finally {
            analyzeBtn.classList.remove("hidden");
            loadingBar.classList.add("hidden");
        }
    }

    // ── Render Results ──
    function renderResults(data) {
        // Key Metrics
        const metricsCard = document.getElementById("metricsCard");
        const metricsGrid = document.getElementById("metricsGrid");
        const f = data.features;

        const keyMetrics = [
            { label: "Duration", value: `${f.duration_seconds?.toFixed(2)}s` },
            { label: "Sample Rate", value: `${f.sample_rate_hz?.toLocaleString()} Hz` },
            { label: "RMS Energy", value: f.rms_energy?.toFixed(4) },
            { label: "Tempo (BPM)", value: f.estimated_tempo_bpm?.toFixed(1) },
            { label: "Spectral Centroid", value: `${f.spectral_centroid_mean_hz?.toFixed(0)} Hz` },
            { label: "Loudness", value: `${f.loudness_db?.toFixed(1)} dB` },
        ];

        metricsGrid.innerHTML = keyMetrics.map(m => `
            <div class="metric-item">
                <div class="metric-value">${m.value}</div>
                <div class="metric-label">${m.label}</div>
            </div>
        `).join("");
        metricsCard.style.display = "block";

        // AI Analysis
        if (data.ai_analysis) {
            document.getElementById("aiAnalysisContent").textContent = data.ai_analysis;
            document.getElementById("aiAnalysisCard").style.display = "block";
        }

        // Plots
        if (data.plots) {
            audioPlots = data.plots;
            showPlot("waveform");
            document.getElementById("plotsCard").style.display = "block";
        }

        // Feature Table
        const tbody = document.getElementById("featuresTableBody");
        tbody.innerHTML = Object.entries(f).map(([k, v]) => `
            <tr>
                <td>${k.replace(/_/g, " ")}</td>
                <td>${typeof v === "number" ? v.toFixed(6) : v}</td>
            </tr>
        `).join("");
        document.getElementById("featTableCard").style.display = "block";
    }

    // ── Plot Tabs ──
    plotTabs.forEach(tab => {
        tab.addEventListener("click", () => {
            plotTabs.forEach(t => t.classList.remove("active"));
            tab.classList.add("active");
            showPlot(tab.dataset.plot);
        });
    });

    function showPlot(key) {
        currentPlot = key;
        const img = document.getElementById("plotImage");
        if (audioPlots[key]) {
            img.src = `data:image/png;base64,${audioPlots[key]}`;
        }
    }

    // ── Feature Table Toggle ──
    if (featTableToggle) {
        featTableToggle.addEventListener("click", () => {
            const body = document.getElementById("featTableBody");
            body.style.display = body.style.display === "none" ? "block" : "none";
        });
    }

    // ── Helpers ──
    function formatBytes(bytes) {
        if (bytes < 1024) return bytes + " B";
        if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
        return (bytes / (1024 * 1024)).toFixed(2) + " MB";
    }

    function showError(msg) {
        loadingBar.classList.add("hidden");
        analyzeBtn.classList.remove("hidden");
        const errDiv = document.createElement("div");
        errDiv.style.cssText = "background:rgba(204,51,68,0.2);border:1px solid #cc3344;border-radius:8px;padding:1rem;margin:1rem 0;color:#ff6b6b;";
        errDiv.textContent = "❌ " + msg;
        document.querySelector(".card-body").appendChild(errDiv);
        setTimeout(() => errDiv.remove(), 5000);
    }
});
