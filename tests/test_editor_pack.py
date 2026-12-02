"""Editor pack: layers, captions and timelines line up with the rendered montage."""

import json
import xml.etree.ElementTree as ET
import zipfile

from qvp.overlay.editor_pack import fcp7_xml, fcpxml, layout, srt, write_editor_pack
from qvp.overlay.encode import montage_times
from qvp.overlay.spans import AyahSpan, RecitationRun


def _span(s, a, x, y, text="نص"):
    return AyahSpan(
        surah=s, ayah=a, start_ms=x, end_ms=y, confidence=0.9, word_count=3, text=text
    )


def _runs():
    r1 = RecitationRun(
        1_000, 9_000, [_span(1, 1, 1_000, 4_000), _span(1, 2, 3_900, 9_000)], rakat=1
    )
    r2 = RecitationRun(
        20_033,
        31_517,
        [_span(2, 1, 20_033, 25_000), _span(2, 2, 25_400, 31_517)],
        rakat=1,
    )
    return [r1, r2]


def test_layout_matches_the_montage_clock():
    runs, fps = _runs(), 30
    pruns, items = layout(runs, fps)
    frames = list(montage_times(runs, fps))
    assert pruns[-1].end_f == len(frames)
    assert [p.start_f for p in pruns] == [0, pruns[0].end_f]  # back to back
    # every frame inside an item belongs to that ayah's run and time range
    for it in items:
        for k in range(it.start_f, it.end_f):
            run, t = frames[k]
            assert run.start_ms <= t <= run.end_ms
            assert it.src_start_ms - 34 <= t <= it.src_end_ms + 34
    # the overlapping ayah hands over at the next one's start
    assert items[0].end_f == items[1].start_f
    # a gap inside a run stays empty
    assert items[3].start_f > items[2].end_f
    for p in pruns:
        assert p.src_out_f - p.src_in_f == p.end_f - p.start_f


def test_srt_both_clocks():
    runs, fps = _runs(), 30
    _, items = layout(runs, fps)
    s = srt(items, fps, {"1:1": ("In the name of Allah",)})
    first = s.split("\n\n")[0].split("\n")
    assert first[:2] == ["1", "00:00:00,000 --> 00:00:02,900"]
    assert first[2] and first[3] == "In the name of Allah"  # Uthmani, then translation
    o = srt(items, fps, original=True)
    assert "00:00:20,033 --> 00:00:25,000" in o
    assert s.count("-->") == 4


def test_timelines_are_valid_xml():
    pruns, items = layout(_runs(), 30)
    kw = dict(
        fps=30, width=1920, height=1080, name="Night & 1", source_name="night 1.m4a"
    )
    x = ET.fromstring(
        fcp7_xml(pruns, items, source_has_video=False, **kw).split("\n", 2)[2]
    )
    assert x.tag == "xmeml"
    vt = x.findall("./sequence/media/video/track")
    assert (
        len(vt) == 1 and len(vt[0].findall("clipitem")) == 4
    )  # audio-only source: ayahs only
    at = x.findall("./sequence/media/audio/track/clipitem")
    assert [c.find("in").text for c in at] == ["30", str(round(20.033 * 30))]
    xv = ET.fromstring(
        fcp7_xml(pruns, items, source_has_video=True, **kw).split("\n", 2)[2]
    )
    assert len(xv.findall("./sequence/media/video/track")) == 2
    f = ET.fromstring(fcpxml(pruns, items, **kw).split("\n", 2)[2])
    clips = f.findall(".//spine/asset-clip")
    assert len(clips) == 2 and clips[0].get("start") == "1s"
    conn = clips[1].findall("video")
    # connected-clip offsets are in the parent's source time
    assert conn[0].get("offset") == clips[1].get("start")
    assert f.find(".//event").get("name") == "Night & 1"


def test_write_pack(tmp_path):
    from qvp.overlay.render import RenderOptions

    runs = _runs()
    spans = [s.to_dict() for r in runs for s in r.spans]
    (tmp_path / "spans.json").write_text(
        json.dumps(spans, ensure_ascii=False), encoding="utf-8"
    )
    zp = tmp_path / "pack.zip"
    info = write_editor_pack(
        str(tmp_path),
        str(zp),
        opts=RenderOptions(width=320, height=180, show_translation=False),
        source_name="night.m4a",
        source_has_video=False,
    )
    assert info["ayahs"] == 4 and info["parts"] == 2
    with zipfile.ZipFile(zp) as z:
        names = set(z.namelist())
        assert {
            "timeline.xml",
            "timeline.fcpxml",
            "ayahs.srt",
            "ayahs-original.srt",
            "cuts.json",
            "README.txt",
        } <= names
        assert "layers/0001_1-1.png" in names and "layers/0004_2-2.png" in names
        assert json.loads(z.read("cuts.json"))["source"] == "night.m4a"
        from io import BytesIO

        from PIL import Image

        img = Image.open(BytesIO(z.read("layers/0001_1-1.png")))
        assert img.mode == "RGBA" and img.size == (320, 180)
