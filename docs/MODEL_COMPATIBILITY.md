# AI models: compatibility, licences and design decisions

This note records which models were evaluated, what each one actually does, and why the pipeline is built
the way it is.

## Summary

| Model | What it really does | Licence | Runtime | Decision |
|---|---|---|---|---|
| **ISNet-Anime** (SkyTNT/anime-segmentation, `isnetis.onnx`) | Per-pixel soft mask "anime character vs. background"; 1024×1024 input | Apache-2.0 (code; the Hugging Face model card also states apache-2.0) | ONNX Runtime (CPU / CUDA / DirectML) | **Main per-frame model** |
| **U²-Net** (`u2net.onnx`) | Salient-object detection, trained on DUTS (real photos) | Apache-2.0 | ONNX Runtime | Not used: clearly weaker on anime |
| **SAM 2.1** (Meta) | Promptable segmentation and tracking with memory; several objects with IDs | Apache-2.0 (code and weights) | PyTorch | Not used (see below) |
| **Robust Video Matting** | Temporal video matting of **people** | GPL-3.0 | PyTorch / ONNX | Not used: copyleft would apply to the whole app; trained on humans |
| OpenCV (DIS optical flow, morphology, guided filtering) | Classical image processing | Apache-2.0 | `opencv-python` | Temporal consistency and edge refinement |

## Findings that shaped the pipeline

1. **ISNet-Anime marks all characters at once.** It is a semantic mask, not an instance mask. Selecting one
   character is therefore done by tracking regions of the refined mask through each scene.
2. **Soft edges.** The network works at 1024 px; after upscaling to 1080p the edge is blurred. A colour guided
   filter at full resolution, followed by a sharpening curve biased towards keeping thin structures, aligns
   the edge with the line art (contour error 0.088 → 0.022 on an anti-aliased test frame; 1-px strand alpha
   0.26 → 0.48).
3. **Detail mode.** A second pass on a crop around every detected character gives the network 1.5–2× more
   pixels per character. The zoomed result may only change pixels near the first-pass mask, so it adds detail
   but cannot invent new objects.
4. **Interior holes.** Dark eyes or an open mouth are sometimes predicted as background. Enclosed holes whose
   colour differs from the real background around the character are filled; holes that show the real
   background stay transparent.
5. **Weights licence.** The repository metadata of `skytnt/anime-seg` states apache-2.0. For commercial
   redistribution it is still worth confirming the licence of the weight file with the model author.
6. **Verification.** Weights are downloaded only from the URL in `models/registry.json` (pinned revision) and
   are rejected unless their SHA-256 matches.

## Why not SAM 2

SAM 2 would make it possible to separate characters that touch each other. It needs PyTorch (≈2.5–3 GB of
downloads) and its video predictor keeps frames and state in memory. On the target class of machines
(8 GB RAM, 4 GB VRAM) this is at the limit, so tracking is implemented without an extra model: regions of the
refined mask at ¼ resolution are followed forward and backward through each scene, with scene cuts respected.
SAM 2 remains an option for an optional "heavy" mode.

## Export formats with alpha

| Format | FFmpeg encoder | Pixel format | Audio |
|---|---|---|---|
| WebM | `libvpx-vp9` | `yuva420p` | Opus |
| MOV | `prores_ks -profile:v 4444` | `yuva444p10le` | PCM |
| PNG sequence | `png` | `rgba` | separate `audio.wav` |

The application checks at start-up which of these encoders the installed FFmpeg provides. MP4 / H.264 does
not support transparency and is used only for black-and-white mattes and for editor exports with an opaque
background.
