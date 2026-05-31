# Palm Field

Webcam-based interactive gesture art built with plain HTML, CSS, JavaScript, Canvas API, WebRTC, and MediaPipe Hands.

## Concept

Palm Field connects hand gestures with thermal neon typography. One raised index finger writes glowing heat-map ink, two fingers erase it through a cold dissolve field, three stable fingers trigger a warm heart bloom response, an open palm releases fragments, and two hands generate an energy bridge with stretched typography particles.

## Features

- Webcam activation through WebRTC
- Real-time hand tracking with MediaPipe Hand Landmarker
- Low-pass filtered hand and fingertip coordinates
- One-hand, one-finger Write Mode
- One-hand, two-finger Erase Mode
- One-hand, three-finger Heart Bloom Mode with 300ms stable activation
- One open-palm Bloom Mode for text, emoji, and symbol fragments
- Two-hand Dual Interaction Mode
- Thermal red/orange/yellow/cyan brush diffusion
- Persistent glowing ink strokes with velocity-sensitive thickness
- Soft dissolve erasing with cooling particles
- Distance-reactive dual-hand energy bridge and auto typography
- Procedural Web Audio API sound layer with mode-reactive synthesis
- Spatial audio mapping from hand position, velocity, and two-hand distance
- Fullscreen immersive mode
- GitHub Pages friendly static file structure

## Files

- `index.html`: Fullscreen experience markup and minimal controls
- `styles.css`: Minimal dark media-art interface
- `script.js`: Camera, hand tracking, gesture logic, and Canvas rendering

## Run

Use a local server so the browser allows webcam access:

```bash
python3 -m http.server 8000
```

Then open:

```text
http://localhost:8000
```

GitHub Pages deployment works by uploading these static files directly.
