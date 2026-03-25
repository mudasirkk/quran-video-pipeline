/**
 * QVP Theme Picker — Theme selection, customization, and live preview
 *
 * Handles:
 *   - Preset theme card selection
 *   - Color picker updates
 *   - Typography / layout controls
 *   - Live preview frame generation via /api/preview
 *   - Save custom theme via /api/themes POST
 *   - Submit selected theme via /api/submit
 */

(function () {
    "use strict";

    var currentTheme = {};
    var previewDebounceTimer = null;
    var bgConfig = { type: "theme", path: "" };
    var displayText = "both";
    var textPosition = "center";
    var textBgOpacity = 0.0;
    var textBgColor = "#000000";

    // ── Init ────────────────────────────────────────────────────

    function init() {
        currentTheme = JSON.parse(JSON.stringify(window.QVP.currentTheme || {}));

        initThemeCards();
        initColorControls();
        initTypoControls();
        initLayoutControls();
        initTransitionControls();
        initActions();
        initSubmit();

        // Initial preview
        requestPreview();
    }

    // ── Theme card selection ────────────────────────────────────

    function initThemeCards() {
        document.querySelectorAll(".theme-card").forEach(function (card) {
            card.addEventListener("click", function () {
                var name = this.dataset.theme;

                // Update active state
                document.querySelectorAll(".theme-card").forEach(function (c) {
                    c.classList.remove("theme-card--active");
                });
                this.classList.add("theme-card--active");

                // Fetch full theme data
                fetch("/api/themes/" + name)
                    .then(function (r) { return r.json(); })
                    .then(function (theme) {
                        currentTheme = theme;
                        syncControlsToTheme();
                        requestPreview();
                    });
            });
        });
    }

    // ── Sync controls to current theme ──────────────────────────

    function syncControlsToTheme() {
        var colors = currentTheme.colors || {};
        document.querySelectorAll("#color-controls input[type='color']").forEach(function (input) {
            var key = input.dataset.key;
            var val = getNestedValue(currentTheme, key);
            if (val) input.value = val;
        });

        var typo = currentTheme.typography || {};
        setVal("arabic-size", typo.arabic_size || 46);
        setVal("english-size", typo.english_size || 17);
        setText("arabic-size-val", (typo.arabic_size || 46) + "px");
        setText("english-size-val", (typo.english_size || 17) + "px");

        var layout = currentTheme.layout || {};
        setChecked("show-translation", layout.show_translation !== false);
        setChecked("show-ornaments", layout.show_ornaments !== false);
        setChecked("show-progress-bar", layout.show_progress_bar !== false);
        setChecked("show-surah-badge", layout.show_surah_badge !== false);

        var trans = (currentTheme.transitions || {}).between_ayahs || {};
        setVal("trans-ayah-type", trans.type || "dissolve");
        setVal("trans-ayah-ms", trans.duration_ms || 400);
    }

    // ── Color controls ──────────────────────────────────────────

    function initColorControls() {
        document.querySelectorAll("#color-controls input[type='color']").forEach(function (input) {
            input.addEventListener("input", function () {
                setNestedValue(currentTheme, this.dataset.key, this.value);
                debouncedPreview();
            });
        });
    }

    // ── Typography controls ─────────────────────────────────────

    function initTypoControls() {
        var arabicSize = document.getElementById("arabic-size");
        var englishSize = document.getElementById("english-size");

        if (arabicSize) {
            arabicSize.addEventListener("input", function () {
                var v = parseInt(this.value, 10);
                setText("arabic-size-val", v + "px");
                if (!currentTheme.typography) currentTheme.typography = {};
                currentTheme.typography.arabic_size = v;
                debouncedPreview();
            });
        }
        if (englishSize) {
            englishSize.addEventListener("input", function () {
                var v = parseInt(this.value, 10);
                setText("english-size-val", v + "px");
                if (!currentTheme.typography) currentTheme.typography = {};
                currentTheme.typography.english_size = v;
                debouncedPreview();
            });
        }
    }

    // ── Layout controls ─────────────────────────────────────────

    function initLayoutControls() {
        var mappings = [
            ["show-translation", "show_translation"],
            ["show-ornaments", "show_ornaments"],
            ["show-progress-bar", "show_progress_bar"],
            ["show-surah-badge", "show_surah_badge"],
        ];

        mappings.forEach(function (pair) {
            var el = document.getElementById(pair[0]);
            if (el) {
                el.addEventListener("change", function () {
                    if (!currentTheme.layout) currentTheme.layout = {};
                    currentTheme.layout[pair[1]] = this.checked;
                    debouncedPreview();
                });
            }
        });
    }

    // ── Transition controls ─────────────────────────────────────

    function initTransitionControls() {
        var typeEl = document.getElementById("trans-ayah-type");
        var msEl = document.getElementById("trans-ayah-ms");

        function updateTrans() {
            if (!currentTheme.transitions) currentTheme.transitions = {};
            if (!currentTheme.transitions.between_ayahs) currentTheme.transitions.between_ayahs = {};
            if (typeEl) currentTheme.transitions.between_ayahs.type = typeEl.value;
            if (msEl) currentTheme.transitions.between_ayahs.duration_ms = parseInt(msEl.value, 10);
        }

        if (typeEl) typeEl.addEventListener("change", updateTrans);
        if (msEl) msEl.addEventListener("change", updateTrans);
    }

    // ── Background / text controls (exposed on window.QVP) ────

    window.QVP.updateBgType = function (type) {
        var fileInput = document.getElementById("bg-file-input");
        if (fileInput) fileInput.style.display = (type === "theme") ? "none" : "block";
        bgConfig.type = type;
    };

    window.QVP.updateBgPath = function (path) {
        bgConfig.path = path;
    };

    window.QVP.updateDisplayText = function (value) {
        displayText = value;
    };

    window.QVP.updateTextPosition = function (value) {
        textPosition = value;
    };

    window.QVP.updateTextBgOpacity = function (value) {
        textBgOpacity = value;
    };

    window.QVP.updateTextBgColor = function (value) {
        textBgColor = value;
    };

    // ── Actions ─────────────────────────────────────────────────

    function initActions() {
        var btnSave = document.getElementById("btn-save-theme");
        if (btnSave) {
            btnSave.addEventListener("click", function () {
                var name = prompt("Theme name:", currentTheme.name || "My Custom Theme");
                if (!name) return;
                currentTheme.name = name;

                fetch("/api/themes", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(currentTheme),
                })
                .then(function (r) { return r.json(); })
                .then(function (data) {
                    alert("Theme saved as: " + data.name);
                });
            });
        }

        var btnReset = document.getElementById("btn-reset");
        if (btnReset) {
            btnReset.addEventListener("click", function () {
                var activeName = window.QVP.currentThemeName || "midnight-navy";
                fetch("/api/themes/" + activeName)
                    .then(function (r) { return r.json(); })
                    .then(function (theme) {
                        currentTheme = theme;
                        syncControlsToTheme();
                        requestPreview();
                    });
            });
        }

        var btnRefresh = document.getElementById("btn-refresh-preview");
        if (btnRefresh) {
            btnRefresh.addEventListener("click", function () {
                requestPreview();
            });
        }
    }

    // ── Submit ──────────────────────────────────────────────────

    function initSubmit() {
        var btn = document.getElementById("btn-submit");
        if (!btn) return;

        btn.addEventListener("click", function () {
            btn.disabled = true;
            btn.textContent = "Applying theme...";

            var submitPayload = { data: currentTheme };
            submitPayload.background = bgConfig;
            submitPayload.display_text = displayText;
            submitPayload.text_position = textPosition;
            submitPayload.text_bg_opacity = textBgOpacity;
            submitPayload.text_bg_color = textBgColor;

            fetch("/api/submit", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(submitPayload),
            })
            .then(function (r) { return r.json(); })
            .then(function () {
                document.body.innerHTML =
                    '<div style="display:flex;flex-direction:column;align-items:center;justify-content:center;height:100vh;background:#1a1a2e;color:#e0e0e0;font-family:sans-serif;">' +
                    '<h1 style="font-size:2.5rem;margin-bottom:0.5rem;">Theme Applied</h1>' +
                    '<p style="font-size:1.1rem;color:#aaa;">The pipeline is continuing. You can close this tab.</p>' +
                    '</div>';
                setTimeout(function () { window.close(); }, 3000);
            })
            .catch(function (err) {
                btn.disabled = false;
                btn.textContent = "Use This Theme & Continue";
                console.error("Submit error:", err);
                alert("Failed to submit. Check console for details.");
            });
        });
    }

    // ── Preview ─────────────────────────────────────────────────

    function requestPreview() {
        var loading = document.getElementById("preview-loading");
        var img = document.getElementById("preview-img");
        if (loading) loading.style.display = "flex";
        if (img) img.style.display = "none";

        fetch("/api/preview", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ theme: currentTheme }),
        })
        .then(function (r) { return r.json(); })
        .then(function (data) {
            if (data.image && img) {
                img.src = data.image;
                img.style.display = "block";
                if (loading) loading.style.display = "none";
            } else if (data.error) {
                if (loading) loading.textContent = "Preview error: " + data.error;
            }
        })
        .catch(function (err) {
            if (loading) loading.textContent = "Preview unavailable";
            console.error("Preview error:", err);
        });
    }

    function debouncedPreview() {
        clearTimeout(previewDebounceTimer);
        previewDebounceTimer = setTimeout(requestPreview, 500);
    }

    // ── Helpers ─────────────────────────────────────────────────

    function getNestedValue(obj, dotPath) {
        var parts = dotPath.split(".");
        var cur = obj;
        for (var i = 0; i < parts.length; i++) {
            if (!cur || typeof cur !== "object") return undefined;
            cur = cur[parts[i]];
        }
        return cur;
    }

    function setNestedValue(obj, dotPath, value) {
        var parts = dotPath.split(".");
        var cur = obj;
        for (var i = 0; i < parts.length - 1; i++) {
            if (!cur[parts[i]] || typeof cur[parts[i]] !== "object") {
                cur[parts[i]] = {};
            }
            cur = cur[parts[i]];
        }
        cur[parts[parts.length - 1]] = value;
    }

    function setVal(id, val) {
        var el = document.getElementById(id);
        if (el) el.value = val;
    }

    function setText(id, text) {
        var el = document.getElementById(id);
        if (el) el.textContent = text;
    }

    function setChecked(id, checked) {
        var el = document.getElementById(id);
        if (el) el.checked = checked;
    }

    // ── Boot ────────────────────────────────────────────────────

    document.addEventListener("DOMContentLoaded", init);
})();
