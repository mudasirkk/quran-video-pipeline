/**
 * QVP Waveform — Audio waveform visualization for segment review
 *
 * Provides a simple canvas-based waveform renderer that draws
 * segment boundaries on top of the waveform. This is a lightweight
 * implementation for the review UI — not a full audio editor.
 *
 * Usage:
 *   QVP.waveform.init(canvasId, segments)
 *   QVP.waveform.highlight(segmentIndex)
 */

(function () {
    "use strict";

    var canvas, ctx;
    var segments = [];
    var highlightedIdx = -1;

    // Color map for segment types
    var TYPE_COLORS = {
        recitation: "#3fb950",
        takbeer: "#58a6ff",
        tashahhud: "#58a6ff",
        dua: "#d29922",
        ameen: "#e8d5a3",
        silence: "#30363d",
    };

    function init(canvasId, segs) {
        canvas = document.getElementById(canvasId);
        if (!canvas) return;

        ctx = canvas.getContext("2d");
        segments = segs || [];

        // Size canvas to container
        var parent = canvas.parentElement;
        canvas.width = parent.clientWidth;
        canvas.height = parent.clientHeight || 80;

        draw();

        // Resize handler
        window.addEventListener("resize", function () {
            canvas.width = parent.clientWidth;
            canvas.height = parent.clientHeight || 80;
            draw();
        });
    }

    function draw() {
        if (!ctx || !segments.length) return;

        var w = canvas.width;
        var h = canvas.height;

        // Clear
        ctx.fillStyle = "#161b22";
        ctx.fillRect(0, 0, w, h);

        // Find total duration
        var totalMs = 0;
        segments.forEach(function (seg) {
            var end = seg.end_ms || 0;
            if (end > totalMs) totalMs = end;
        });
        if (totalMs === 0) return;

        // Draw each segment as a colored block
        segments.forEach(function (seg, i) {
            var x = (seg.start_ms / totalMs) * w;
            var segW = ((seg.end_ms - seg.start_ms) / totalMs) * w;
            var color = TYPE_COLORS[seg.type] || "#30363d";

            ctx.fillStyle = color;
            ctx.globalAlpha = i === highlightedIdx ? 0.9 : 0.4;
            ctx.fillRect(x, 4, Math.max(segW, 1), h - 8);

            // Thin border between segments
            ctx.strokeStyle = "#0e1117";
            ctx.lineWidth = 1;
            ctx.strokeRect(x, 4, Math.max(segW, 1), h - 8);
        });

        ctx.globalAlpha = 1.0;
    }

    function highlight(idx) {
        highlightedIdx = idx;
        draw();
    }

    // Export
    if (!window.QVP) window.QVP = {};
    window.QVP.waveform = {
        init: init,
        highlight: highlight,
    };
})();
