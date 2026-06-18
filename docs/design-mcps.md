# Design-step MCPs

These MCP servers support the **design** step of the pipeline — deciding what the
alpha overlay and the app UIs (`qvp/overlay/review.py`, `qvp/audio/editor.py`)
should look like, and iterating on that look. They are wired in `.mcp.json` at the
repo root. Run `/mcp` in Claude Code to see status and authenticate.

| MCP | Role | Transport | Auth | Works in a remote/cloud session? |
|---|---|---|---|---|
| **playwright** | Open the review/editor pages and HTML overlay mockups, screenshot them, click through — the *see → critique → tune* loop. | local (`npx @playwright/mcp`) | none | Yes (downloads a browser on first run) |
| **mobbin** | Reference real-world app UI screens, flows & patterns for the review/editor design. | http | **OAuth (Mobbin account)** | No — sign-in is interactive; authenticate in your **local** Claude Code |
| **magic** | Generate polished UI components from a prompt (`/ui …`) to seed the app design. | local (`npx @21st-dev/magic`) | **API key** | Only once `MAGIC_API_KEY` is set |
| **google-fonts** | Browse/preview font families + metadata for the translation face & Latin pairings. | http | none | Yes (network permitting) |

## Setup

```bash
# Magic: get a key at https://21st.dev/magic/console, then export it
export MAGIC_API_KEY="sk-..."          # add to your shell profile / .env

# Mobbin: authenticate interactively (opens a browser)
claude mcp add mobbin --scope user --transport http https://api.mobbin.com/mcp
# then: /mcp  →  mobbin  →  Authenticate

# Playwright + Google Fonts need nothing — they start on demand from .mcp.json
```

## How each one is used here

- **mobbin** — pull reference screens for the *app UIs* (timeline editors, waveform
  editors, review/approval flows, slider-heavy settings panels). Drives the
  references section of `docs/design-moodboard.html`.
- **magic** — scaffold candidate components (timeline, span table, slider rack,
  preset picker). It leans React, while our apps are server-rendered Flask
  single-pages, so treat its output as *reference/snippets*, not drop-in code.
- **google-fonts** — explore the **translation** face + Latin pairings, and the
  Arabic faces that live on Google Fonts (Amiri, Scheherazade New, Noto Naskh
  Arabic, Reem Kufi, Aref Ruqaa, Lateef, Markazi Text).
- **playwright** — screenshot the current pages and the moodboard mockups for
  before/after comparison, and drive visual iteration on changes.

## Caveat — mushaf fonts are not on Google Fonts

The gold-standard Quran faces (**KFGQPC Uthmanic Hafs**, **Amiri Quran**) are *not*
in the Google Fonts catalog. Keep sourcing those via `fonts/download_fonts.sh`
(see `render.py` `_ARABIC_FONT_CANDIDATES`). The Google Fonts MCP is for the
translation/Latin side and for previewing the GF-hosted Arabic faces only.
