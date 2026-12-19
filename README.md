# Photogrammetry Pipeline

<p align="center">
  <strong>A from-scratch photogrammetry pipeline implemented in C++, OpenGL and GLSL.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Status-In%20Development-yellow?style=flat-square" />
  <img src="https://img.shields.io/badge/Progress-13%2F13%20Steps-brightgreen?style=flat-square" />
</p>

## About

This is a personal project aimed at recreating a fully functional photogrammetry pipeline from scratch, implementing its core algorithms in **C++, OpenGL and GLSL**.

The project follows an algorithmic reverse-engineering approach: studying existing research papers and reference implementations, understanding their underlying mathematics and computational architectures, and reimplementing them without relying on CUDA or high-level deep learning frameworks.

The pipeline is built around four major components:

- **SuperPoint** — Feature detection and description.
- **SuperGlue** — Feature matching.
- **Structure from Motion (SfM)** — Camera pose estimation and sparse reconstruction.
- **3D Gaussian Splatting** — 3D scene reconstruction and rendering.

## Tech Stack

- Visual Studio 2026
- C++20
- OpenGL 4.3+
- GLSL Compute Shaders

## Libraries and External Dependencies

- GLFW
- GLAD
- ImGui
- GLM
- stb_image

## Development Environment

| Component | Specification |
|---|---|
| CPU | AMD Ryzen 5 5600X |
| GPU | AMD Radeon RX 6650 XT |
| RAM | 16 GB |

## Roadmap

- [x] ~~**SuperPoint — C++ / GLSL implementation**~~
- [x] ~~**SuperPoint — GPU optimization**~~
- [x] ~~**SuperGlue — C++ / GLSL implementation**~~
- [x] ~~**SuperGlue — C++ / GLSL implementation**~~
- [x] ~~**SuperPoint + SuperGlue integration**~~
- [x] ~~**Feature matching and geometric verification (RANSAC)**~~
- [x] ~~**SfM — Camera pose estimation**~~
- [x] ~~**SfM — Feature triangulation**~~
- [x] ~~**Bundle Adjustment**~~
- [x] ~~**Sparse 3D reconstruction**~~
- [x] ~~**3D viewer (sparse model and Gaussian splats)**~~
- [x] ~~**3D Gaussian Splatting implementation**~~
- [x] ~~**Complete pipeline integration**~~

## Usage: photos to Gaussian splats

Run from the `LearnOpenGL/` folder. Mode 11 runs feature matching, geometric verification, camera poses, sparse reconstruction and Gaussian splatting in one go, then opens the 3D viewer on the result:

```powershell
.\x64\Debug\CppSuperPoint.exe --mode full --images "C:\path\to\photos"
```

Without arguments, choose 11 in the menu and type the photo folder. The photos need EXIF focal length and should all be the same size. Results from an earlier photo set in `Resources/` (Features, Matches, Geometry, Pose, Triangulation, BundleAdjustment, Sparse) are deleted first. The trained model is `Resources/GaussianSplatting/point_cloud.ply` (the whole scene, background included) and `point_cloud_object.ply` (the photographed object alone, cropped to where the cameras point). The viewer shows the object-only model by default. `--mode gs-analyze` reports where a model's Gaussians are and writes the object-only file for an existing model.

## What's New

Everything after SuperPoint and SuperGlue is new in this update: the full Structure-from-Motion back end, 3D Gaussian splatting, a 3D viewer and a one-command pipeline. On the 102-photo test set (a fossil ammonite on a stand), the pipeline places 101 of 102 cameras at 0.67 px mean reprojection error, and the trained splat scores 18.66 dB PSNR on held-out photos.

### New modes

| Mode | Command | What it does |
|---|---|---|
| 4 | `--mode geometry` | Geometric verification: 8-point fundamental matrix with GPU RANSAC, Sampson error |
| 5 | `--mode pose` | Relative pose per pair from F and EXIF intrinsics, refined by robust least squares |
| 6 | `--mode triangulation` | Chains pairwise poses and triangulates multi-view tracks on the GPU |
| 7 | `--mode ba` | Bundle adjustment of all cameras and points (Levenberg-Marquardt, Cauchy loss, outlier rounds) |
| 8 | `--mode sparse` | Incremental reconstruction: best starting pair, then PnP registration, triangulation and bundle adjustment as the model grows |
| 9 | `--mode viewer` | 3D viewer: points, camera frustums, look through any photo, colour by error, Gaussian splats |
| 10 | `--mode gs` | 3D Gaussian splatting training in GLSL compute shaders (no CUDA) |
| 11 | `--mode full` | Runs modes 1, 4, 5, 8 and 10 on a photo folder, then opens the viewer |
| — | `--mode gs-analyze` | Reports where a model's Gaussians are and writes the object-only model |
| — | `--mode gs-check` | Checks the training gradients against numerical derivatives |

`--images <folder>` sets the photo folder for any mode.

### Gaussian splatting

- Full training loop on the GPU: tile-based forward and backward rasterizer, GPU radix sort, Adam, L1 + SSIM loss, spherical harmonics up to degree 3, densification (clone and split), pruning and opacity resets. 19 `GS_*` compute shaders; works on AMD GPUs without float atomics.
- The background starts as Gaussians seeded along photo pixel rays, coloured by those pixels.
- Saving drops Gaussians no camera sees and nearly transparent ones, and writes two models: `point_cloud.ply` (whole scene) and `point_cloud_object.ply` (only the photographed object, cropped to where the cameras point).
- Every 8th photo is held out; test renders and scores go to `test_<iteration>/`.
- The main settings can be changed without rebuilding, through environment variables: `GS_ITERATIONS`, `GS_MAX_SIDE`, `GS_LAMBDA_DSSIM`, `GS_DENSIFY_GRAD`, `GS_DENSIFY_UNTIL`, `GS_MIN_OPACITY`, `GS_OPACITY_RESET`, `GS_SH_DEGREE`, `GS_MAX_GAUSSIANS`, `GS_POSITION_LR`, `GS_BACKGROUND` (0 = off), `GS_PROFILE`, and for the object crop `GS_CROP_SCALE`, `GS_CROP_MIN_OPACITY`, `GS_CROP_MAX_SIZE`. Each run prints the settings it used.

### Other changes

- **EXIF reader:** camera intrinsics come from the photos' focal length, scaled separately per axis to the network resolution.
- **Matching:** every pair of photos is matched by default (`matchAllPairs`), so photos from different camera orbits are linked; saved features are reused instead of re-running SuperPoint (`reuseFeatures`). The window keeps responding during long runs.
- **Pose:** each pair's pose is refined after the initial estimate, which cut two-view reprojection error from 6–270 px to 0.3 px.

### Bug fixes

- Wrong intrinsics when width and height are rounded to multiples of 8 separately.
- Geometry summary that always reported every pair as accepted.
- Triangulated two-view points placed on the first camera's ray instead of between both rays.
- Stale pose files from earlier runs read by later stages.
- Crash (`GImGui was nullptr`) when clicking the window during training or matching.

### Timing (102 photos, Debug build)

About 80 minutes from photos to splats: feature detection ~26 min, matching all 5,151 pairs 14 min, geometry, pose and sparse reconstruction about 4 min, training 38 min for 30,000 iterations (about 6.5 min for 7,000). The Release build is faster.

## Reference Images

Refer to the [`ReferenceImages`](./ReferenceImages/) folder for explanatory diagrams and visual representations of the pipeline architecture and its individual components.

## References

- [SuperPoint — DeTone et al. (2018)](https://arxiv.org/abs/1712.07629)
- [SuperGlue — Sarlin et al. (2020)](https://arxiv.org/abs/1911.11763)

## Author

**Becem Mhamdi**

[GitHub](https://github.com/becem2)

---

<p align="center">
  <i>He who spares the wicked, harms the good .</i>
</p>
