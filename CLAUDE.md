# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What it is

Multi-Cali Anything (IROS 2025, arXiv 2503.00737): refines the intrinsics of a large fixed camera array
from ordinary scene images. It is an add-on to COLMAP or Pixel-Perfect SfM: it reads their sparse models
(one per frame), pulls the extrinsics towards the known ones and shares the intrinsics between frames.

## Build

- `docker build -t calibration:1.0 .` gives the dependencies only (CUDA 11.7, Ceres 2.1.0, COLMAP 3.8, LightGlue,
  hloc 1.4, pixsfm). The project itself is compiled afterwards from `src/` with CMake (C++20 + CUDA).
- `CUDA_ARCHITECTURES` is set in `src/CMakeLists.txt` (86). The `ARG` of the same name in the Dockerfile stands before
  `FROM`, so it is empty in the build stage and COLMAP is built for the default architectures.

## Pipeline (`script/`, then `src/`)

1. `gather_images.py`: Multiface `<camera>/<frame>.png` to `frame<F>/camera<C>_frame<F>.png`.
2. `pixelsfm_batch.py` (SuperPoint + SuperGlue + pixsfm, result in `refined/`) or `colmap_batch.py` (`sparse/0/`).
3. `extract_dense_features.py`: S2DNet 16x16x128 half-float patches around the triangulated keypoints, in SQLite.
4. `calibration <sfm> <features.sqlite> <KRT> --mode 1 --output <dir>`; `--mode` takes a number (0 COLMAP,
   1 Pixel-Perfect SfM). The README's `--mode pixelsfm` is only valid for step 3.

## Architecture (`src/`)

- `main.cpp`: arguments, loading, similarity alignment of each model to the KRT cameras, cost maps, optimisation, saving.
- `Reconstruction`: COLMAP text models. Camera and frame names are cut from the image file name at fixed positions.
- `CostMap.cu`: robust reference feature per point (IRLS, Cauchy 0.25) and 3-channel cost maps, on the GPU.
- `BundleAdjuster`: Ceres problem with six terms (lambda0 reprojection, 1/2 rotation/translation prior,
  3 dense features, 4/5 spread of focal length/principal point); lambda1, 2, 4, 5 double until lambda1 > 1e6.
  It also prints the errors against the KRT intrinsics (Eq. 14-21) and stores them in `history.csv`.

## Docker demo (`docker/`)

- `Dockerfile.demo`: on top of `calibration:1.0`, adds the S2DNet weights and the compiled program.
- `fetch_multiface.py`: 38 cameras x 8 frames of Multiface (CC BY-NC 4.0; never commit or publish the images).
- `run_demo.sh`: the whole pipeline; `STAGES`, `INPUT=pixelsfm|colmap`, `FRAMES` select parts.
- `evaluate.py`: table against the paper and `[demo] RESULT: PASS|FAIL`.
