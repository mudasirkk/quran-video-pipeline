# Markut Language Reference

Markut is a **stack-based, domain-specific language** for video editing. You write a `MARKUT` file describing your edits, and the `markut` tool translates it into ffmpeg commands to cut and concatenate video chunks into a final output. Created by Alexey Kutepov (tsoding) for editing Twitch VODs for the Tsoding Daily YouTube channel.

---

## How It Works

Markut uses a **postfix (reverse Polish) notation**. You push values onto a stack, then call commands that pop their arguments off the stack and perform actions (defining chunks, setting parameters, etc.). The evaluator processes tokens left to right.

---

## Data Types

| Type | Syntax | Examples |
|------|--------|---------|
| **Timestamp** | `HH:MM:SS.mmm`, `MM:SS.mmm`, `SS.mmm`, or just `SS` | `1:23:45.678`, `5:30.0`, `120`, `0:00` |
| **String** | Double or single quoted, with escape sequences | `"video.mp4"`, `'hello'` |

**Timestamp resolution** is in milliseconds internally (`Millis int64`).

**String escape sequences**: `\0` (null), `\n` (newline), `\r` (carriage return), `\\` (backslash), `\"` or `\'` (quote), `\xHH` (hex byte).

---

## Comments

```
// Single line comment

/* Block
   comment */
```

---

## Operators

| Operator | Signature | Description |
|----------|-----------|-------------|
| `+` | `<a:Timestamp> <b:Timestamp> -- <result:Timestamp>` | Add two timestamps |
| `-` | `<a:Timestamp> <b:Timestamp> -- <result:Timestamp>` | Subtract: `a - b` |

---

## Stack Manipulation Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `dup` | `<a> -- <a> <a>` | Duplicate top of stack |
| `drop` | `<a> --` | Remove top of stack |
| `swap` | `<b> <a> -- <a> <b>` | Swap top two elements |
| `over` | `<a> <b> -- <a> <b> <a>` | Copy second element to top |

---

## Core Video Editing Functions

### `input`
**Signature:** `<filePath:String> --`
**Category:** Misc

Sets the current input video file for all subsequent `chunk` calls.

```
"my-stream.mp4" input
```

### `chunk`
**Signature:** `<start:Timestamp> <end:Timestamp> --`
**Category:** Chunk

Defines a segment (chunk) of the current input video between `start` and `end`. These chunks are what get rendered and concatenated into the final video.

```
// Keep the segment from 5 minutes to 12 minutes
5:00.0 12:00.0 chunk
```

### `blur`
**Signature:** `--`
**Category:** Chunk

Blurs the last defined chunk (applies `boxblur=50:5` ffmpeg filter). Useful for hiding sensitive information on screen.

```
1:30:00.0 1:31:00.0 chunk blur
```

### `removed`
**Signature:** `--`
**Category:** Chunk

Removes (deletes) the last defined chunk. Useful for temporarily disabling a chunk without deleting the line — you can remove `removed` later to re-enable it.

```
5:00.0 10:00.0 chunk removed   // This chunk won't be included
```

### `unfinished`
**Signature:** `--`
**Category:** Chunk

Marks the last chunk as unfinished. Used with the `markut watch` subcommand, which skips unfinished chunks and monitors the file until all are finished.

```
2:00:00.0 2:30:00.0 chunk unfinished
```

### `cut`
**Signature:** `<padding:Timestamp> --`
**Category:** Misc

Defines a cut point after the last chunk (for reviewing transitions with `markut cut`). The padding specifies how much context around the cut to include.

```
5:00.0 10:00.0 chunk
3 cut   // 3-second padding around this cut for review
10:00.0 15:00.0 chunk
```

### `chapter`
**Signature:** `<timestamp:Timestamp> <title:String> --`
**Category:** Misc

Defines a YouTube chapter within the *next* chunk. The timestamp is relative to the input video. Chapters are validated: the first must start at `00:00:00` of the output, and each must be at least 10 seconds long.

```
5:00.0 "Introduction" chapter
5:00.0 30:00.0 chunk
```

---

## FFmpeg Configuration Functions

### `video_codec`
**Signature:** `<codec:String> --`
Default: `"libx264"`

```
"libx265" video_codec
```

### `video_bitrate`
**Signature:** `<bitrate:String> --`
Default: `"4000k"`

```
"6000k" video_bitrate
```

### `audio_codec`
**Signature:** `<codec:String> --`
Default: `"aac"`

```
"libopus" audio_codec
```

### `audio_bitrate`
**Signature:** `<bitrate:String> --`
Default: `"300k"`

```
"192k" audio_bitrate
```

### `outf`
**Signature:** `<flag:String> --`

Appends an extra output flag to every chunk's ffmpeg command.

```
"-vf" outf "scale=1280:720" outf
```

### `inf`
**Signature:** `<flag:String> --`

Appends an extra input flag to every chunk's ffmpeg command.

### `chunk_outf`
**Signature:** `<flag:String> --`

Appends an extra output flag to only the last defined chunk.

---

## Chat Log Functions (for Twitch VODs)

### `chat`
**Signature:** `<path:String> --`

Loads a chat log CSV file (from twitchchatdownloader.com). Used to embed chat messages as subtitles via `markut chat`.

```
"chat-log.csv" chat
```

### `chat_offset`
**Signature:** `<start:Timestamp> <end:Timestamp> --`

Removes chat messages between `start` and `end` and shifts subsequent messages backward. Useful when the chat log doesn't align with the video.

### `no_chat`
**Signature:** `--`

Clears the currently loaded chat log.

---

## File & String Functions

### `include`
**Signature:** `<path:String> --`

Includes and evaluates another MARKUT file. Fails if the file doesn't exist.

```
"common-settings.markut" include
```

### `include_if_exists`
**Signature:** `<path:String> --`

Like `include`, but silently skips if the file doesn't exist.

### `home`
**Signature:** `-- <path:String>`

Pushes the `$HOME` environment variable onto the stack.

### `concat`
**Signature:** `<a:String> <b:String> -- <a++b:String>`

Concatenates two strings.

```
home "/.markut" concat include_if_exists
```

---

## Configuration File

Markut looks for `~/.markut` on startup and evaluates it before the main MARKUT file. Use it for default codec/bitrate settings.

---

## CLI Subcommands

| Subcommand | Description |
|------------|-------------|
| `markut final -markut MARKUT` | Render the complete final video |
| `markut summary -markut MARKUT` | Print a summary (chunks, chapters, cuts, durations) |
| `markut chunk -markut MARKUT -chunk N` | Render only chunk number N |
| `markut cut -markut MARKUT` | Render cut previews for reviewing transitions |
| `markut fixup -input FILE` | Convert input to transport stream (`.ts`) for concatenation |
| `markut chat -markut MARKUT` | Generate SubRip subtitles from chat logs |
| `markut watch -markut MARKUT` | Monitor MARKUT file and render chunks as they're finished |
| `markut prune -markut MARKUT` | Remove rendered chunk files no longer referenced |
| `markut funcs` | List all available language functions |
| `markut help` | Show available subcommands |

---

## Complete Example

```
// Set encoding parameters
"libx264" video_codec
"6000k" video_bitrate
"aac" audio_codec
"300k" audio_bitrate

// Set input video
"stream-2024-01-15.mp4" input

// Load Twitch chat for subtitles
"chat-log.csv" chat

// Chapter: Introduction
0:00.0 "Intro" chapter

// Keep the intro segment
0:00.0 5:30.0 chunk

// Chapter: Main content
5:30.0 "Building the Parser" chapter

// Keep the main coding segment
5:30.0 1:15:00.0 chunk

// Skip a bathroom break (just don't make a chunk for it)

// Keep the wrap-up
1:20:00.0 1:35:00.0 chunk

// Blur out a chunk where credentials were shown on screen
1:35:00.0 1:35:30.0 chunk blur

// Continue with the rest
1:35:30.0 2:00:00.0 chunk

// Using timestamp arithmetic
1:00:00.0 30:00.0 + 1:00:00.0 chunk  // equivalent to 1:30:00.0 2:00:00.0 chunk (but already used above, just as an example)
```

Then render with:
```bash
go build && ./markut final
```
