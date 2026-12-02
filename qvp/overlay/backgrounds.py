"""
Backgrounds behind the ayah text, composited by ffmpeg.

Python only renders the text layer (RGBA, exactly as for the transparent
overlay).  When a style has a background, ffmpeg reads it as a second input
-- a colour, a still image, a looping clip, or one of the generated
built-ins -- scales it to cover the canvas, darkens / blurs / slowly zooms it,
and overlays the text on top, writing an H.264 ``.mp4``.

Built-in backgrounds are generated procedurally (no licences, no network)
the first time they are used and cached as seamless loops under
``~/.qvp/backgrounds`` (``QVP_BACKGROUNDS_DIR`` overrides).
"""

from __future__ import annotations

import hashlib
import math
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from qvp.overlay.style import Background, hex_to_rgb

LOOP_S = 12  # generated loops are this long and wrap seamlessly
GEN_FPS = 30
_VERSION = "v2"  # bump to regenerate cached built-ins after changes

# name -> (description, animated?)
BUILTINS: dict[str, tuple[str, bool]] = {
    "night-sky": ("Deep blue sky with softly twinkling stars", True),
    "gradient-drift": ("Slow drifting teal / violet / gold light", True),
    "geometric": ("Gold eight-point star pattern with a passing sheen", True),
    "soft-light": ("Warm bokeh lights rising slowly", True),
    "midnight": ("Navy gradient", False),
    "emerald": ("Deep green gradient", False),
    "sand": ("Warm sand gradient", False),
    "charcoal": ("Charcoal gradient", False),
}
_STATIC_GRADIENTS = {
    "midnight": ("#050b1a", "#173056"),
    "emerald": ("#021b16", "#0e4d3d"),
    "sand": ("#2a1d0c", "#8a6a3a"),
    "charcoal": ("#0c0c0e", "#2c2d33"),
}


def backgrounds_dir() -> str:
    d = os.environ.get("QVP_BACKGROUNDS_DIR") or os.path.join(
        os.path.expanduser("~"), ".qvp", "backgrounds"
    )
    return d


def builtin_list() -> list[dict]:
    return [
        {"name": n, "description": d, "animated": a} for n, (d, a) in BUILTINS.items()
    ]


# ---- Resolving a Background to an ffmpeg input -------------------------


def resolve_source(bg: Background, width: int, height: int) -> tuple[str, str]:
    """``(kind, path_or_colour)`` ffmpeg can read: ``color`` / ``image`` / ``video``."""
    if bg.kind == "color":
        return "color", bg.value or "#000000"
    if bg.kind == "gradient":
        colors = [c.strip() for c in (bg.value or "#000000,#202020").split(",")]
        return "image", gradient_png(colors, width, height)
    if bg.kind in ("image", "video"):
        if not os.path.isfile(bg.value):
            raise FileNotFoundError(f"background file not found: {bg.value}")
        return bg.kind, bg.value
    if bg.kind == "builtin":
        name = bg.value or "night-sky"
        if name not in BUILTINS:
            raise ValueError(f"unknown built-in background {name!r}")
        if name in _STATIC_GRADIENTS:
            return "image", gradient_png(list(_STATIC_GRADIENTS[name]), width, height)
        return "video", builtin_clip(name, width, height)
    raise ValueError(f"no ffmpeg source for background kind {bg.kind!r}")


def input_args(
    bg: Background, width: int, height: int, fps: int, start_frame: int = 0
) -> list[str]:
    """ffmpeg input options (ending in ``-i ...``) for the background.

    ``start_frame`` starts a looping video that far in, so a video rendered
    in chunks plays the background on without a jump at each join.
    """
    kind, src = resolve_source(bg, width, height)
    if kind == "color":
        r, g, b = hex_to_rgb(src)
        return [
            "-f",
            "lavfi",
            "-i",
            f"color=c=0x{r:02x}{g:02x}{b:02x}:s={width}x{height}:r={fps}",
        ]
    if kind == "image":
        return ["-loop", "1", "-framerate", str(fps), "-i", src]
    seek = []
    if start_frame:
        dur = video_duration(src)
        offset = (start_frame / fps) % dur if dur else 0
        if offset > 0:
            seek = ["-ss", f"{offset:.3f}"]
    return [*seek, "-stream_loop", "-1", "-i", src]


def video_duration(path: str, ffprobe: str = "ffprobe") -> float:
    """Length of a video file in seconds (0 if unknown)."""
    try:
        out = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                path,
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return float(out.strip() or 0)
    except (OSError, subprocess.CalledProcessError, ValueError):
        return 0.0


def filter_chain(
    bg: Background, width: int, height: int, fps: int, start_frame: int = 0
) -> str:
    """Filters turning the raw background input into a ``width x height`` layer."""
    w, h = width, height
    parts = [f"fps={fps}"]
    if bg.zoom and bg.kind in ("image", "gradient"):
        # Cover at 1.25x, then a slow breathing zoom (60 s period).
        zw, zh = int(w * 1.25) // 2 * 2, int(h * 1.25) // 2 * 2
        parts += [
            f"scale={zw}:{zh}:force_original_aspect_ratio=increase",
            f"crop={zw}:{zh}",
            (
                f"zoompan=z='1.06+0.05*sin(2*PI*(on+{start_frame})/({fps}*60))'"
                ":x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
                f":d=1:s={w}x{h}:fps={fps}"
            ),
        ]
    else:
        parts += [
            f"scale={w}:{h}:force_original_aspect_ratio=increase",
            f"crop={w}:{h}",
        ]
    if bg.blur > 0:
        parts.append(f"gblur=sigma={bg.blur:g}")
    if bg.dim > 0:
        k = 1 - bg.dim
        parts.append(f"colorchannelmixer=rr={k:.3f}:gg={k:.3f}:bb={k:.3f}")
    parts += ["setsar=1", "format=yuv420p"]
    return ",".join(parts)


def composite_filter(
    bg: Background, width: int, height: int, fps: int, start_frame: int = 0
) -> str:
    """``-filter_complex`` putting the text layer (input 0) over input 1."""
    return (
        f"[1:v]{filter_chain(bg, width, height, fps, start_frame)}[bg];"
        "[bg][0:v]overlay=0:0:format=auto:shortest=1,format=yuv420p[v]"
    )


def background_still(
    bg: Background, width: int, height: int, t: float = 1.0, ffmpeg: str = "ffmpeg"
) -> Image.Image:
    """One frame of the background exactly as the encoder will see it."""
    if not bg.enabled:
        return Image.new("RGB", (width, height), (0, 0, 0))
    args = input_args(bg, width, height, GEN_FPS)
    if args[-2] == "-i" and args[0] == "-stream_loop":
        args = ["-ss", f"{t:.2f}", *args]
    cmd = [
        ffmpeg,
        "-v",
        "error",
        *args,
        "-vf",
        filter_chain(bg, width, height, GEN_FPS),
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-",
    ]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    import io

    return Image.open(io.BytesIO(out)).convert("RGB")


# ---- Generated assets --------------------------------------------------


def _cache_path(stem: str, ext: str) -> str:
    d = os.path.join(backgrounds_dir(), "builtin")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{stem}.{ext}")


def gradient_png(colors: list[str], width: int, height: int) -> str:
    """A vertical gradient through *colors* (top to bottom), cached as PNG."""
    key = hashlib.sha1(f"{colors}{width}x{height}".encode()).hexdigest()[:12]
    path = _cache_path(f"gradient_{key}", "png")
    if not os.path.isfile(path):
        _vertical_gradient([hex_to_rgb(c) for c in colors], width, height).save(path)
    return path


def _vertical_gradient(rgbs, width, height) -> Image.Image:
    stops = np.linspace(0, 1, len(rgbs))
    ys = np.linspace(0, 1, height)
    cols = np.stack([np.interp(ys, stops, [c[i] for c in rgbs]) for i in range(3)], -1)
    arr = np.repeat(cols[:, None, :], width, axis=1)
    # A touch of noise prevents banding once H.264 quantizes the gradient.
    arr += np.random.default_rng(7).normal(0, 0.8, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def builtin_clip(name: str, width: int, height: int, ffmpeg: str = "ffmpeg") -> str:
    """Path of the generated loop for *name*, rendering it on first use.

    Generated at half the canvas resolution (soft imagery upscales cleanly;
    4x fewer pixels to compute) and scaled up by the composite filter.
    """
    gw, gh = max(2, width // 2) // 2 * 2, max(2, height // 2) // 2 * 2
    path = _cache_path(f"{name}_{gw}x{gh}_{_VERSION}", "mp4")
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        return path
    print(f"  Generating background '{name}' ({LOOP_S}s loop) ...")
    gen = _GENERATORS[name](gw, gh)
    n = LOOP_S * GEN_FPS
    tmp = path + ".part.mp4"
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{gw}x{gh}",
        "-r",
        str(GEN_FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        tmp,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for k in range(n):
            proc.stdin.write(gen(k / n).tobytes())
    finally:
        proc.stdin.close()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed generating background {name!r}")
    os.replace(tmp, path)
    return path


def _night_sky(w: int, h: int):
    rng = np.random.default_rng(11)
    base = np.asarray(
        _vertical_gradient([(3, 6, 20), (10, 18, 48), (28, 30, 70)], w, h), np.float32
    )
    n = int(w * h / 1400)
    xs, ys = rng.uniform(0, w, n), rng.uniform(0, h * 0.95, n)
    size = rng.choice([0.6, 0.9, 1.3, 2.0], n, p=[0.5, 0.3, 0.15, 0.05])
    bright = rng.uniform(0.35, 1.0, n)
    speed = rng.integers(1, 4, n)  # integer cycles per loop -> seamless
    phase = rng.uniform(0, 2 * math.pi, n)

    def frame(t: float) -> np.ndarray:
        img = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(img)
        tw = bright * (0.55 + 0.45 * np.sin(2 * math.pi * speed * t + phase))
        for x, y, s, b in zip(xs, ys, size, tw, strict=True):
            d.ellipse((x - s, y - s, x + s, y + s), fill=int(255 * b))
        glow = np.asarray(img.filter(ImageFilter.GaussianBlur(0.8)), np.float32) / 255
        star = np.asarray(img, np.float32) / 255
        light = np.clip(star + glow * 0.8, 0, 1)[..., None]
        out = base + light * (np.array([235, 238, 255], np.float32) - base)
        return np.clip(out, 0, 255).astype(np.uint8)

    return frame


def _gradient_drift(w: int, h: int):
    sw, sh = max(16, w // 4), max(16, h // 4)  # compute small, upscale smooth
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    xx, yy = xx / sw, yy / sh
    blobs = [  # colour, radius, (cx, cy, ax, ay, cycles, phase)
        ((12, 110, 120), 0.55, (0.3, 0.4, 0.22, 0.18, 1, 0.0)),
        ((90, 40, 140), 0.6, (0.7, 0.6, 0.2, 0.2, 1, 2.1)),
        ((170, 120, 40), 0.4, (0.5, 0.8, 0.3, 0.12, 2, 4.0)),
    ]
    base = np.array([6, 10, 22], np.float32)

    def frame(t: float) -> np.ndarray:
        acc = np.zeros((sh, sw, 3), np.float32) + base
        for color, r, (cx, cy, ax, ay, cyc, ph) in blobs:
            a = 2 * math.pi * cyc * t + ph
            px, py = cx + ax * math.cos(a), cy + ay * math.sin(a)
            fall = np.exp(-(((xx - px) ** 2 + (yy - py) ** 2) / (r * r)) * 3.0)
            acc += fall[..., None] * np.array(color, np.float32) * 0.8
        small = Image.fromarray(np.clip(acc, 0, 255).astype(np.uint8), "RGB")
        return np.asarray(small.resize((w, h), Image.BICUBIC))

    return frame


def _star_pattern(w: int, h: int, cell: int) -> Image.Image:
    """Eight-point star (khatam) lattice, drawn as gold lines."""
    img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(img)
    r = cell * 0.42
    lw = max(1, cell // 40)
    for gy in range(-1, h // cell + 2):
        for gx in range(-1, w // cell + 2):
            cx, cy = gx * cell + cell / 2, gy * cell + cell / 2
            for rot in (0, math.pi / 4):  # two overlapping squares
                pts = [
                    (
                        cx + r * math.cos(rot + k * math.pi / 2),
                        cy + r * math.sin(rot + k * math.pi / 2),
                    )
                    for k in range(4)
                ]
                d.line([*pts, pts[0]], fill=255, width=lw)
            # links to the neighbouring stars
            d.line([(cx + r, cy), (cx + cell - r, cy)], fill=160, width=lw)
            d.line([(cx, cy + r), (cx, cy + cell - r)], fill=160, width=lw)
    return img


def _geometric(w: int, h: int):
    cell = max(40, min(w, h) // 5)
    lines = np.asarray(_star_pattern(w, h, cell), np.float32) / 255
    soft = (
        np.asarray(
            Image.fromarray((lines * 255).astype(np.uint8)).filter(
                ImageFilter.GaussianBlur(max(1, cell // 30))
            ),
            np.float32,
        )
        / 255
    )
    base = np.asarray(_vertical_gradient([(4, 22, 20), (8, 40, 36)], w, h), np.float32)
    gold = np.array([212, 170, 90], np.float32)
    xx = np.arange(w, dtype=np.float32)[None, :] / w
    yy = np.arange(h, dtype=np.float32)[:, None] / h

    def frame(t: float) -> np.ndarray:
        # A diagonal sheen sweeps across once per loop (wraps seamlessly).
        pos = (xx + yy * 0.5 - t * 1.5) % 1.5
        sheen = np.exp(-((pos - 0.75) ** 2) / 0.02)
        strength = (0.28 + 0.55 * sheen)[..., None]
        light = np.clip(lines * 0.8 + soft * 0.6, 0, 1)[..., None] * strength
        out = base + light * (gold - base)
        return np.clip(out, 0, 255).astype(np.uint8)

    return frame


def _soft_light(w: int, h: int):
    rng = np.random.default_rng(5)
    n = 34
    xs = rng.uniform(0, 1, n)
    y0 = rng.uniform(0, 1, n)
    rad = rng.uniform(0.02, 0.08, n) * min(w, h)
    cyc = rng.integers(1, 3, n)  # rises 1-2 screen heights per loop
    sway = rng.uniform(0, 2 * math.pi, n)
    cols = rng.choice(3, n)
    palette = np.array([[255, 196, 120], [255, 230, 170], [255, 150, 90]], np.float32)
    base = np.asarray(_vertical_gradient([(14, 8, 4), (34, 20, 10)], w, h), np.float32)

    def frame(t: float) -> np.ndarray:
        layer = np.zeros((h, w, 3), np.float32)
        img = Image.new("RGB", (w, h))
        d = ImageDraw.Draw(img)
        for i in range(n):
            y = ((y0[i] - cyc[i] * t) % 1.0) * (h + 2 * rad[i]) - rad[i]
            x = xs[i] * w + 0.02 * w * math.sin(2 * math.pi * t + sway[i])
            c = tuple(int(v * 0.32) for v in palette[cols[i]])
            d.ellipse((x - rad[i], y - rad[i], x + rad[i], y + rad[i]), fill=c)
        layer = np.asarray(
            img.filter(ImageFilter.GaussianBlur(min(w, h) / 90)), np.float32
        )
        return np.clip(base + layer, 0, 255).astype(np.uint8)

    return frame


_GENERATORS = {
    "night-sky": _night_sky,
    "gradient-drift": _gradient_drift,
    "geometric": _geometric,
    "soft-light": _soft_light,
}
