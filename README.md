<div align="center">

# ✂️ Anime Cutout Studio

**Cut anime characters out of video with a clean transparent background — and edit the result in a built-in video editor.**

![Platform](https://img.shields.io/badge/platform-Windows%2010%20%7C%2011-0078D6?logo=windows&logoColor=white)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)
![UI](https://img.shields.io/badge/UI-PySide6%20(Qt%206)-41CD52?logo=qt&logoColor=white)
![AI](https://img.shields.io/badge/AI-ONNX%20Runtime-005CED?logo=onnx&logoColor=white)
![Video](https://img.shields.io/badge/video-FFmpeg-007808?logo=ffmpeg&logoColor=white)
![Tests](https://img.shields.io/badge/tests-80%20passing-brightgreen)

</div>

---

Anime Cutout Studio is a desktop application for **AI-powered anime character extraction from video**.
It keeps fine hair strands, eyes and line-art edges, keeps the mask stable from frame to frame, and exports
real alpha-channel video (WebM VP9, ProRes 4444, PNG sequences). An integrated **non-destructive video editor**
lets you trim, cut, delete individual frames, rearrange clips, work with audio and export to MP4 / MOV / WebM —
with background removal applied to exactly the frames you keep.

> The user interface is in Russian. The code, comments and documentation are in English.

## ✨ Features

### Background removal (anime-specific)

| | |
|---|---|
| 🧠 **Anime segmentation model** | [ISNet-Anime](https://github.com/SkyTNT/anime-segmentation) via ONNX Runtime — on GPU (CUDA or DirectML) or CPU |
| 🔍 **Detail mode** | A second, zoomed pass on every detected character → more pixels for hair, eyelashes and small details |
| ✏️ **Crisp edges** | Colour guided filter at full resolution snaps the soft network edge to the actual line art — contour error reduced ×4 on test frames, 1-px hair strands preserved |
| 👁 **Eyes & interior details** | Holes left by the network inside the character (eyes, open mouth) are filled when their colour does not match the real background; real gaps (between arm and body) stay transparent |
| 🎞 **Temporal stability** | Automatic scene-cut detection + optical-flow temporal median: one-frame flicker is removed, real motion (blinks, head turns, waving hair) is kept, nothing is smoothed across cuts |
| 🎯 **Character selection** | *All characters*, *main character (auto)* or *click to select* — tracked forward and backward through each scene; nothing is invented while a character is off-screen |
| 🖌 **Manual correction** | Green / red brush (add / remove), size & hardness, undo, copy a correction to a whole frame range |
| 🌈 **Colour decontamination** | Removes the old-background fringe from semi-transparent edges before export |
| 📊 **Quality report** | Flicker, mask breaks, contour jitter, leftover background, holes — with a clickable list of problem frames |
| 💾 **Resumable processing** | Every mask is written atomically to disk; stop or crash at any time and continue where you left off |

### Video editor

| | |
|---|---|
| 📁 **Media library** | Import MP4, MOV, AVI, MKV, WebM (button or drag & drop) with thumbnail, duration, resolution, FPS and size |
| ✂️ **Non-destructive editing** | Split, trim start / end, delete a range, keep only a selection, reorder clips by drag & drop — instant, with unlimited undo / redo |
| 🎞 **Frame-by-frame editing** | Filmstrip of thumbnails; select single frames (Ctrl), ranges (Shift) and delete them — the rest is joined automatically |
| 🧭 **Professional timeline** | Time ruler, video track with thumbnails, audio track with waveform, zoom, draggable selection handles, playhead |
| ▶️ **Preview** | Play / pause / stop, frame step, speed 0.25× – 2×, full screen, frame-accurate and millisecond-accurate navigation |
| 🔊 **Audio** | Remove, mute, volume 0–200 %, extract to WAV / MP3 / M4A, add an external track (mix or replace, offset for sync) |
| 🪄 **AI background in the editor** | Runs the same background-removal pipeline only for the frames used in the edit; transparent, colour or image background |
| 📤 **Export** | MP4 (H.264 / H.265), MOV, WebM · original / 1080p / 720p / 480p · FPS, quality or bitrate, audio bitrate · progress & cancel |
| 🔒 **Safe by design** | Source files are never modified or overwritten; a cancelled export leaves no broken file |

## 🧩 How it works

```mermaid
flowchart LR
    V[Video file] --> D[Frame-accurate decoder<br/>OpenCV + FFprobe]
    D --> N[ISNet-Anime<br/>full frame + zoomed detail pass]
    N --> R[Clean-up<br/>crumbs · interior details]
    R --> T[Temporal stabilisation<br/>scene cuts · optical flow]
    T --> E[Edge refinement<br/>guided filter at full res]
    E --> S[Character selection<br/>& tracking]
    S --> M[Manual brush edits]
    M --> X[Export with alpha<br/>WebM VP9 · ProRes 4444 · PNG]
    M --> ED[Video editor timeline]
    ED --> O[MP4 · MOV · WebM<br/>with synced audio]
```

Video is never loaded into memory as a whole: frames are decoded on demand, masks live on disk, previews use
a bounded LRU cache, and exports are streamed frame by frame into FFmpeg. Edits are a list of references to
source frame ranges; audio for each piece is cut from the exact same time range, so sound stays in sync after
any cut, deletion or reordering.

## 🚀 Getting started

### Requirements

- Windows 10 / 11 (64-bit)
- Python 3.10 – 3.12 (64-bit)
- [FFmpeg](https://ffmpeg.org/) with `ffprobe` (e.g. `winget install Gyan.FFmpeg`)
- 8 GB RAM recommended; an NVIDIA / AMD / Intel GPU is optional

### Installation

Clone this repository (or use **Code → Download ZIP**), then in the project folder run:

```bat
install.bat
```

`install.bat` creates a virtual environment in `.venv` and installs the dependencies.

**Optional — GPU acceleration** (NVIDIA, AMD or Intel, no CUDA installation needed):

```bat
install_gpu.bat
```

This switches ONNX Runtime to the DirectML build and verifies it; if anything fails, it restores the CPU build.

### Run

```bat
run.bat
```

You can also drag a video onto `run.bat`. On the first run the app offers to download the ISNet-Anime model
(176 MB) from Hugging Face; the file is verified by SHA-256 before use.

### Manual setup (without the .bat files)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt onnxruntime      # or onnxruntime-directml for GPU
python main.py
```

## 🎬 Typical workflows

**Cut a character out of a clip**

1. *Background Removal* page → open a video.
2. *Test on frame* to check quality, then *Process video*.
3. Optionally pick a character (*Characters* panel) and fix details with the brush (*Correction* tab).
4. *Tools → Quality report* (Ctrl+R) to jump to problem frames.
5. *File → Export with transparency* (Ctrl+E): WebM VP9, MOV ProRes 4444 or PNG sequence.

**Edit a video**

1. *Media Library* → import one or more videos.
2. *Video Editor* → cut, delete frames, reorder clips, adjust audio.
3. Optional: enable *Remove background in the edit* → *Remove background (needed frames)*.
4. *Export video* → MP4, MOV or WebM.

## ⌨️ Keyboard shortcuts

| Video editor | | Background removal | |
|---|---|---|---|
| `Space` | Play / pause | `Space` | Play / pause |
| `←` / `→` | Previous / next frame | `←` / `→` | Previous / next frame |
| `S` | Split at playhead | `K` | Toggle keyframe |
| `Q` / `W` | Trim start / end | `B` | Brush on / off |
| `I` / `O` | Selection in / out | `X` | Brush: add ↔ remove |
| `Del` | Delete selection / frames | `[` / `]` | Brush smaller / bigger |
| `Ctrl+Z` / `Ctrl+Y` | Undo / redo | `Ctrl+Z` | Undo brush stroke |
| `F11` | Full screen | `Ctrl+E` / `Ctrl+R` | Export / quality report |
| `Ctrl+Wheel` | Timeline zoom | `Ctrl+S` | Save project |

## 🗂 Project structure

```
anime_cutout_studio/
├── main.py                     entry point
├── config/settings.py          settings (JSON in %APPDATA%), paths
├── core/                       logic, no Qt dependency
│   ├── video_loader.py         metadata, frame-accurate random access, batches
│   ├── anime_segmentation.py   ISNet-Anime inference (CUDA / DirectML / CPU), detail mode
│   ├── model_manager.py        model registry, download, SHA-256 verification
│   ├── video_processor.py      resumable batch processing, refinement pass, scene index
│   ├── mask_refinement.py      clean-up, guided-filter edge refinement
│   ├── detail_protection.py    eyes / mouth / interior details
│   ├── temporal_consistency.py scene cuts, optical flow, flicker suppression
│   ├── character_tracker.py    character selection and tracking
│   ├── mask_edits.py           manual brush corrections
│   ├── alpha_matting.py        colour decontamination, RGBA output
│   ├── mask_store.py           on-disk mask layers (atomic writes)
│   ├── export_manager.py       WebM / ProRes 4444 / PNG / matte export
│   ├── quality_metrics.py      automatic quality report
│   ├── edit_timeline.py        non-destructive editing model, undo / redo
│   ├── edit_render.py          editor export: video + audio graph via FFmpeg
│   └── media_cache.py          thumbnails and waveforms
├── gui/                        PySide6 interface
│   ├── main_window.py          sidebar, pages, menus, project handling
│   ├── editor/                 video editor page, timeline, filmstrip, workers
│   └── …                       preview, timeline, panels, dialogs
├── utils/                      FFmpeg, hardware detection, cache, projects, logging
├── models/registry.json        model sources, revisions, SHA-256, licences
├── docs/                       model compatibility notes
└── tests/                      pytest suite
```

## 🧪 Tests

```bat
run_tests.bat
```

80 automated tests run on real encoded video files, including:

- the **8 quality scenarios** of a character: looking straight, turning the head, turning away, blinking,
  waving hair, moving across the screen, a hand covering the face, leaving the frame and coming back
  (as a control, 7 of 8 fail when the refinement steps are switched off);
- **audio sync after editing**: the test video carries frame-coded images and beeps on known frames — after
  every trim, deletion, join or reorder the output is decoded and each beep must sound on its own frame;
- import of 5 container formats, every export format and resolution, alpha-channel round trips,
  resumable processing after a simulated crash, project save / reopen, cancelled exports.

## 🤖 Models and licences

| Model | Used for | Licence |
|---|---|---|
| [ISNet-Anime](https://huggingface.co/skytnt/anime-seg) (SkyTNT) | character segmentation | Apache-2.0 |

Model weights are **not** stored in this repository. They are downloaded on first use only from the URL in
`models/registry.json` and rejected if the SHA-256 does not match. See
[`docs/MODEL_COMPATIBILITY.md`](docs/MODEL_COMPATIBILITY.md) for the evaluation of other models
(U²-Net, SAM 2, Robust Video Matting) and the reasons behind the current pipeline.

Built with [PySide6](https://doc.qt.io/qtforpython/), [OpenCV](https://opencv.org/),
[NumPy](https://numpy.org/), [ONNX Runtime](https://onnxruntime.ai/) and [FFmpeg](https://ffmpeg.org/).

## ⚠️ Known limitations

- Characters that touch each other are selected together (separating them would need an instance model such as
  SAM 2, which is too heavy for 8 GB machines).
- The editor preview plays video without sound; exported files have fully synchronised audio.
- Clips with a different aspect ratio are letter-boxed when combined in one edit.
