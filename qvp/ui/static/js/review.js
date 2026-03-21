/**
 * QVP Review UI — Segment & Ayah review interactions
 *
 * Handles:
 *   - Checkpoint 1: segment classification toggles, filtering, bulk actions
 *   - Checkpoint 2: ayah timeline display (read-only for now, submit as-is)
 *   - Submit button: POST data to /api/submit, which unblocks the pipeline
 */

(function () {
    "use strict";

    // ── Segment review (Checkpoint 1) ───────────────────────────

    function initSegmentReview() {
        var segments = window.QVP.segments;
        if (!segments) return;

        updateStats();
        updateKeptCount();

        // Keep toggle
        document.querySelectorAll(".keep-toggle").forEach(function (cb) {
            cb.addEventListener("change", function () {
                var idx = parseInt(this.dataset.idx, 10);
                segments[idx].keep = this.checked;
                updateKeptCount();
            });
        });

        // Type change
        document.querySelectorAll(".type-select").forEach(function (sel) {
            sel.addEventListener("change", function () {
                var idx = parseInt(this.dataset.idx, 10);
                segments[idx].type = this.value;
                // Update row styling
                var row = this.closest("tr");
                row.className = "seg-row seg-row--" + this.value;
                updateStats();
            });
        });

        // Filter
        var filterSel = document.getElementById("type-filter");
        if (filterSel) {
            filterSel.addEventListener("change", function () {
                var val = this.value;
                document.querySelectorAll(".seg-row").forEach(function (row) {
                    if (val === "all") {
                        row.style.display = "";
                    } else {
                        var idx = parseInt(row.dataset.idx, 10);
                        row.style.display = segments[idx].type === val ? "" : "none";
                    }
                });
            });
        }

        // Bulk actions
        var btnKeepAll = document.getElementById("btn-keep-all");
        if (btnKeepAll) {
            btnKeepAll.addEventListener("click", function () {
                segments.forEach(function (seg, i) {
                    if (seg.type === "recitation") {
                        seg.keep = true;
                        var cb = document.querySelector('.keep-toggle[data-idx="' + i + '"]');
                        if (cb) cb.checked = true;
                    }
                });
                updateKeptCount();
            });
        }

        var btnUnkeepSilence = document.getElementById("btn-unkeep-silence");
        if (btnUnkeepSilence) {
            btnUnkeepSilence.addEventListener("click", function () {
                segments.forEach(function (seg, i) {
                    if (seg.type === "silence") {
                        seg.keep = false;
                        var cb = document.querySelector('.keep-toggle[data-idx="' + i + '"]');
                        if (cb) cb.checked = false;
                    }
                });
                updateKeptCount();
            });
        }
    }

    function updateStats() {
        var segments = window.QVP.segments;
        if (!segments) return;

        var counts = {};
        segments.forEach(function (seg) {
            counts[seg.type] = (counts[seg.type] || 0) + 1;
        });

        var statsEl = document.getElementById("stats");
        if (!statsEl) return;

        var html = "";
        var types = Object.keys(counts).sort();
        types.forEach(function (t) {
            html += '<span class="stats__item"><strong>' + counts[t] + "</strong> " + t + "</span>";
        });
        statsEl.innerHTML = html;
    }

    function updateKeptCount() {
        var segments = window.QVP.segments;
        if (!segments) return;

        var kept = segments.filter(function (s) { return s.keep; }).length;
        var el = document.getElementById("kept-count");
        if (el) el.textContent = kept;
    }

    // ── Submit handler (both checkpoints) ───────────────────────

    function initSubmit() {
        var btn = document.getElementById("btn-submit");
        if (!btn) return;

        btn.addEventListener("click", function () {
            btn.disabled = true;
            btn.textContent = "Submitting...";

            var data;
            if (window.QVP.segments) {
                data = window.QVP.segments;
            } else if (window.QVP.timeline) {
                data = window.QVP.timeline;
            } else {
                data = null;
            }

            fetch("/api/submit", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ data: data }),
            })
            .then(function (resp) { return resp.json(); })
            .then(function () {
                document.body.innerHTML =
                    '<div style="display:flex;flex-direction:column;align-items:center;justify-content:center;height:100vh;background:#1a1a2e;color:#e0e0e0;font-family:sans-serif;">' +
                    '<h1 style="font-size:2.5rem;margin-bottom:0.5rem;">Review Submitted</h1>' +
                    '<p style="font-size:1.1rem;color:#aaa;">The pipeline is continuing. You can close this tab.</p>' +
                    '</div>';
                setTimeout(function () { window.close(); }, 3000);
            })
            .catch(function (err) {
                btn.disabled = false;
                btn.textContent = "Approve & Continue";
                console.error("Submit error:", err);
                alert("Failed to submit. Check console for details.");
            });
        });
    }

    // ── Init ────────────────────────────────────────────────────

    document.addEventListener("DOMContentLoaded", function () {
        initSegmentReview();
        initSubmit();
    });
})();
