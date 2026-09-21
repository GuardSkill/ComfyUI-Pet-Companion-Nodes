# Changelog

## 1.1.1 - 2026-09-21

- Set the default union-crop safety margin to 3.5% for tighter widget placement.

## 1.1.0 - 2026-09-21

- Add sequence-wide union cropping to transparent GIF export.
- Pad the union foreground and produce a stable dynamic 1:1 canvas.
- Keep one crop for every frame to prevent widget placement jitter.

## 1.0.0 - 2026-08-28

- Add edge-connected first-frame green normalization.
- Add batch chroma keying with soft matte and localized despill.
- Add optional exact first/last endpoint closure.
- Add lossless animated transparent WebP export and checkerboard preview.
