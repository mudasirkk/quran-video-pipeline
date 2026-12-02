"""Editor pack: the overlay as parts for a video editor.

A zip with one transparent PNG per ayah, captions (SRT) and timelines that
place them on the montage, for people who finish the video in Premiere Pro,
DaVinci Resolve or Final Cut Pro instead of using the rendered file:

* ``layers/NNNN_S-A.png``  — the ayah's text layer, exactly as rendered
* ``ayahs.srt``            — captions on the montage (the cut video)
* ``ayahs-original.srt``   — captions on the original, uncut recording
* ``timeline.xml``         — Final Cut Pro 7 XML (Premiere Pro, DaVinci Resolve)
* ``timeline.fcpxml``      — Final Cut Pro
* ``cuts.json``            — the kept parts of the recording
* ``README.txt``

Both timelines hold the recording cut to the recited parts (track 1, linked to
the original file by name, so the editor asks to locate it) and the ayah PNGs
above it. Times come from the same frame clock as the rendered video.
"""

from __future__ import annotations

import io
import json
import os
import zipfile
from dataclasses import dataclass
from fractions import Fraction
from xml.sax.saxutils import escape, quoteattr

from qvp.overlay.spans import AyahSpan, RecitationRun, build_edl


@dataclass
class PackItem:
    """One ayah on the montage, in frames, plus where it sat in the recording."""

    n: int  # layer index (montage order)
    span: AyahSpan
    start_f: int  # montage frames, end exclusive
    end_f: int
    src_start_ms: int
    src_end_ms: int

    @property
    def png(self) -> str:
        return f"layers/{self.n + 1:04d}_{self.span.surah}-{self.span.ayah}.png"


@dataclass
class PackRun:
    run: RecitationRun
    start_f: int  # montage frames, end exclusive
    end_f: int
    src_in_f: int  # recording frames

    @property
    def src_out_f(self) -> int:
        return self.src_in_f + self.end_f - self.start_f


def _f(ms: float, fps: int) -> int:
    return round(ms * fps / 1000)


def layout(runs: list[RecitationRun], fps: int) -> tuple[list[PackRun], list[PackItem]]:
    """Runs and ayahs on the montage's frame grid.

    Matches :func:`qvp.overlay.encode.montage_times`: runs follow each other on
    one output clock, and an ayah shows from its start until the next ayah of
    the run starts (or it ends, or the run ends).
    """
    pruns, items, cum, n = [], [], 0, 0
    for run in runs:
        r0, r1 = _f(cum, fps), _f(cum + run.duration_ms, fps)
        pruns.append(PackRun(run, r0, r1, _f(run.start_ms, fps)))
        for i, sp in enumerate(run.spans):
            nxt = run.spans[i + 1].start_ms if i + 1 < len(run.spans) else run.end_ms
            a = max(sp.start_ms, run.start_ms)
            b = min(sp.end_ms, nxt, run.end_ms)
            s = min(max(_f(cum + a - run.start_ms, fps), r0), r1)
            e = min(max(_f(cum + b - run.start_ms, fps), r0), r1)
            if e > s:
                items.append(PackItem(n, sp, s, e, a, b))
            n += 1
        cum += run.duration_ms
    return pruns, items


# ---- captions -----------------------------------------------------------------


def _srt_ts(ms: float) -> str:
    ms = max(0, round(ms))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1_000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def display_words(span: AyahSpan) -> list[str]:
    """Uthmani words with diacritics when available, else the plain text."""
    from qvp.overlay.arabic_text import uthmani_words

    return uthmani_words(span.surah, span.ayah) or (span.text or span.ref).split()


def srt(
    items: list[PackItem],
    fps: int,
    translations: dict | None = None,
    original: bool = False,
) -> str:
    """SubRip captions: the ayah (Uthmani) and its translation lines."""
    translations = translations or {}
    out = []
    for k, it in enumerate(items, 1):
        if original:
            a, b = it.src_start_ms, it.src_end_ms
        else:
            a, b = it.start_f * 1000 / fps, it.end_f * 1000 / fps
        tr = translations.get(it.span.ref) or ()
        if isinstance(tr, str):
            tr = (tr,)
        lines = [
            " ".join(display_words(it.span)),
            *[t.strip() for t in tr if t.strip()],
        ]
        out.append(f"{k}\n{_srt_ts(a)} --> {_srt_ts(b)}\n" + "\n".join(lines) + "\n")
    return "\n".join(out)


# ---- Final Cut Pro 7 XML (Premiere Pro, DaVinci Resolve) ----------------------


def _rate(fps: int) -> str:
    return f"<rate><timebase>{fps}</timebase><ntsc>FALSE</ntsc></rate>"


def fcp7_xml(
    pruns: list[PackRun],
    items: list[PackItem],
    *,
    fps: int,
    width: int,
    height: int,
    name: str,
    source_name: str,
    source_has_video: bool = True,
    source_ms: int | None = None,
) -> str:
    total = pruns[-1].end_f if pruns else 0
    src_dur = (
        _f(source_ms, fps)
        if source_ms
        else max((p.src_out_f for p in pruns), default=0)
    )
    rate = _rate(fps)
    src_file_full = (
        f'<file id="file-src"><name>{escape(source_name)}</name>'
        f"<pathurl>{escape(source_name)}</pathurl>{rate}<duration>{src_dur}</duration>"
        "<media>"
        + (
            f"<video><samplecharacteristics>{rate}<width>{width}</width><height>{height}</height>"
            "</samplecharacteristics></video>"
            if source_has_video
            else ""
        )
        + "<audio><channelcount>2</channelcount></audio></media></file>"
    )
    first_src = [True]

    def src_file():
        if first_src[0]:
            first_src[0] = False
            return src_file_full
        return '<file id="file-src"/>'

    def src_clip(kind: str, i: int, p: PackRun) -> str:
        links = ""
        if source_has_video:
            links = (
                f"<link><linkclipref>v-{i}</linkclipref><mediatype>video</mediatype>"
                "<trackindex>1</trackindex></link>"
                f"<link><linkclipref>a-{i}</linkclipref><mediatype>audio</mediatype>"
                "<trackindex>1</trackindex></link>"
            )
        label = f"Part {i}" + (f" · rakat {p.run.rakat}" if p.run.rakat else "")
        return (
            f'<clipitem id="{kind}-{i}"><name>{escape(label)}</name><duration>{src_dur}</duration>'
            f"{rate}<start>{p.start_f}</start><end>{p.end_f}</end>"
            f"<in>{p.src_in_f}</in><out>{p.src_out_f}</out>{src_file()}"
            + (
                "<sourcetrack><mediatype>audio</mediatype><trackindex>1</trackindex></sourcetrack>"
                if kind == "a"
                else ""
            )
            + f"{links}</clipitem>"
        )

    v1 = (
        "".join(src_clip("v", i, p) for i, p in enumerate(pruns, 1))
        if source_has_video
        else ""
    )
    a1 = "".join(src_clip("a", i, p) for i, p in enumerate(pruns, 1))
    still = (
        f"<media><video><samplecharacteristics>{rate}<width>{width}</width>"
        f"<height>{height}</height></samplecharacteristics></video></media>"
    )
    v2 = "".join(
        f'<clipitem id="ayah-{it.n + 1}"><name>{escape(it.span.ref)}</name>'
        f"<duration>{it.end_f - it.start_f}</duration>{rate}"
        f"<start>{it.start_f}</start><end>{it.end_f}</end><in>0</in><out>{it.end_f - it.start_f}</out>"
        f'<file id="file-ayah-{it.n + 1}"><name>{escape(os.path.basename(it.png))}</name>'
        f"<pathurl>{escape(it.png)}</pathurl>{rate}<duration>{it.end_f - it.start_f}</duration>"
        f"{still}</file></clipitem>"
        for it in items
    )
    fmt = (
        f"<format><samplecharacteristics>{rate}<width>{width}</width><height>{height}</height>"
        "<pixelaspectratio>square</pixelaspectratio><fielddominance>none</fielddominance>"
        "</samplecharacteristics></format>"
    )
    vtracks = (f"<track>{v1}</track>" if v1 else "") + f"<track>{v2}</track>"
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n<xmeml version="4">'
        f'<sequence id="sequence-1"><name>{escape(name)}</name><duration>{total}</duration>{rate}'
        f"<timecode>{rate}<string>00:00:00:00</string><frame>0</frame><displayformat>NDF</displayformat></timecode>"
        f"<media><video>{fmt}{vtracks}</video>"
        f"<audio><track>{a1}</track></audio></media></sequence></xmeml>\n"
    )


# ---- FCPXML (Final Cut Pro) ---------------------------------------------------


def _t(frames: int, fps: int) -> str:
    """FCPXML rational time, e.g. ``1001/30s``; whole seconds as ``12s``."""
    fr = Fraction(frames, fps)
    return (
        f"{fr.numerator}s"
        if fr.denominator == 1
        else f"{fr.numerator}/{fr.denominator}s"
    )


def fcpxml(
    pruns: list[PackRun],
    items: list[PackItem],
    *,
    fps: int,
    width: int,
    height: int,
    name: str,
    source_name: str,
    source_has_video: bool = True,
    source_ms: int | None = None,
) -> str:
    total = pruns[-1].end_f if pruns else 0
    src_dur = (
        _f(source_ms, fps)
        if source_ms
        else max((p.src_out_f for p in pruns), default=0)
    )
    res = [
        f'<format id="r1" name="FFVideoFormat{height}p{fps}" frameDuration="{_t(1, fps)}" '
        f'width="{width}" height="{height}"/>',
        f'<format id="r2" name="FFVideoFormatRateUndefined" width="{width}" height="{height}"/>',
        f'<asset id="src" name={quoteattr(source_name)} start="0s" duration="{_t(src_dur, fps)}" '
        f'hasVideo="{int(source_has_video)}" hasAudio="1"'
        + (' format="r1"' if source_has_video else "")
        + f' audioSources="1" audioChannels="2"><media-rep kind="original-media" src={quoteattr(source_name)}/></asset>',
    ]
    for it in items:
        res.append(
            f'<asset id="a{it.n + 1}" name={quoteattr(os.path.basename(it.png))} start="0s" duration="0s" '
            f'hasVideo="1" format="r2"><media-rep kind="original-media" src={quoteattr(it.png)}/></asset>'
        )
    by_run: dict[int, list[PackItem]] = {}
    for it in items:
        for k, p in enumerate(pruns):
            if p.start_f <= it.start_f < p.end_f:
                by_run.setdefault(k, []).append(it)
                break
    spine = []
    for k, p in enumerate(pruns):
        conn = "".join(
            # a connected clip's offset is in the parent's (source) time
            f'<video ref="a{it.n + 1}" lane="1" name={quoteattr(it.span.ref)} '
            f'offset="{_t(p.src_in_f + it.start_f - p.start_f, fps)}" '
            f'duration="{_t(it.end_f - it.start_f, fps)}" start="0s"/>'
            for it in by_run.get(k, [])
        )
        label = f"Part {k + 1}" + (f" · rakat {p.run.rakat}" if p.run.rakat else "")
        spine.append(
            f'<asset-clip ref="src" name={quoteattr(label)} offset="{_t(p.start_f, fps)}" '
            f'start="{_t(p.src_in_f, fps)}" duration="{_t(p.end_f - p.start_f, fps)}"'
            + ("" if source_has_video else ' audioRole="dialogue"')
            + f">{conn}</asset-clip>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n<fcpxml version="1.10">'
        f"<resources>{''.join(res)}</resources>"
        f"<library><event name={quoteattr(name)}><project name={quoteattr(name)}>"
        f'<sequence format="r1" duration="{_t(total, fps)}" tcStart="0s" tcFormat="NDF" '
        'audioLayout="stereo" audioRate="48k">'
        f"<spine>{''.join(spine)}</spine></sequence></project></event></library></fcpxml>\n"
    )


# ---- the zip ------------------------------------------------------------------

_README = """Quran overlay - editor pack
==========================

layers/              one transparent PNG per ayah ({w} x {h}), in order
timeline.xml         Premiere Pro (File > Import) and DaVinci Resolve
                     (File > Import > Timeline). Final Cut Pro 7 XML.
timeline.fcpxml      Final Cut Pro (File > Import > XML)
ayahs.srt            captions timed to the cut video
ayahs-original.srt   captions timed to the original, uncut recording
cuts.json            the parts of the recording that were kept

The timelines put the recording, cut to the recited parts ({parts} parts,
{total}), on the bottom track and the ayahs above it, at {fps} fps.
They refer to the recording as "{source}" and to the PNGs as layers/....
Unzip this folder first. When the editor says media is missing or offline,
point it at the recording and at the first PNG in layers/ (it finds the rest).
To use your own camera footage instead, relink the recording to it: the
footage must start at the same moment as the recording.

Each ayah appears and disappears with a hard cut; add a short cross
dissolve (about {fade} ms) to match the rendered video.
"""


def write_editor_pack(
    out_dir: str,
    dest: str | io.BufferedIOBase,
    *,
    style=None,
    opts=None,
    fps: int = 30,
    translations: dict | None = None,
    source_name: str | None = None,
    source_has_video: bool = True,
    source_ms: int | None = None,
    name: str = "Quran overlay",
    layer_png=None,
) -> dict:
    """Write the editor pack for the (reviewed) spans in *out_dir*.

    ``layer_png(n, span)`` may return a path to an already rendered PNG for
    layer *n* (the website's cache); otherwise layers are rendered here.
    Returns ``{"ayahs", "parts", "frames"}``.
    """
    from qvp.overlay.pipeline import _translations, runs_for_render

    runs = runs_for_render(out_dir)
    if opts is None:
        if style is not None:
            from qvp.overlay.style import to_render_options

            opts = to_render_options(style)
        else:
            from qvp.overlay.render import RenderOptions

            opts = RenderOptions()
    if translations is None:
        editions = None
        if style is not None:
            from qvp.overlay.style import translation_editions

            editions = translation_editions(style)
        translations = _translations(runs, editions) if opts.show_translation else {}
    if source_name is None:
        cuts_path = os.path.join(out_dir, "cuts.json")
        src = ""
        if os.path.isfile(cuts_path):
            with open(cuts_path, encoding="utf-8") as f:
                src = json.load(f).get("source") or ""
        source_name = os.path.basename(src) or "recording"

    pruns, items = layout(runs, fps)
    kw = dict(
        fps=fps,
        width=opts.width,
        height=opts.height,
        name=name,
        source_name=source_name,
        source_has_video=source_has_video,
        source_ms=source_ms,
    )
    edl = build_edl(source_name, runs)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for it in items:
            path = layer_png(it.n, it.span) if layer_png else None
            if path:
                z.write(path, it.png, compress_type=zipfile.ZIP_STORED)
            else:
                from qvp.overlay.render import render_ayah_layer

                buf = io.BytesIO()
                render_ayah_layer(
                    it.span, opts, translations.get(it.span.ref, "")
                ).save(buf, format="PNG")
                z.writestr(it.png, buf.getvalue(), compress_type=zipfile.ZIP_STORED)
        z.writestr("timeline.xml", fcp7_xml(pruns, items, **kw))
        z.writestr("timeline.fcpxml", fcpxml(pruns, items, **kw))
        z.writestr("ayahs.srt", srt(items, fps, translations))
        z.writestr("ayahs-original.srt", srt(items, fps, translations, original=True))
        z.writestr("cuts.json", json.dumps(edl, ensure_ascii=False, indent=2))
        z.writestr(
            "README.txt",
            _README.format(
                w=opts.width,
                h=opts.height,
                parts=len(pruns),
                total=edl["total_recitation"],
                fps=fps,
                source=source_name,
                fade=getattr(opts, "fade_ms", 0),
            ),
        )
    return {
        "ayahs": len(items),
        "parts": len(pruns),
        "frames": pruns[-1].end_f if pruns else 0,
    }
