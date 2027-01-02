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
- Windows Media Foundation (video decoding, part of Windows)
- ffmpeg (optional, only for video formats Windows cannot decode)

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
- [x] ~~**SuperPoint + SuperGlue integration**~~
- [x] ~~**Feature matching and geometric verification (RANSAC)**~~
- [x] ~~**SfM — Camera pose estimation**~~
- [x] ~~**SfM — Feature triangulation**~~
- [x] ~~**Bundle Adjustment**~~
- [x] ~~**Sparse 3D reconstruction**~~
- [x] ~~**3D viewer (sparse model and Gaussian splats)**~~
- [x] ~~**3D Gaussian Splatting implementation**~~
- [x] ~~**Complete pipeline integration**~~
- [x] ~~**Video input**~~

## Usage: photos or videos to Gaussian splats

Run from the `LearnOpenGL/` folder. Mode 11 runs feature matching, geometric verification, camera poses, sparse reconstruction and Gaussian splatting in one go, then opens the 3D viewer on the result:

```powershell
.\x64\Release\CppSuperPoint.exe --mode full --images "C:\path\to\photos"
```

Without arguments, choose 11 in the menu and type the folder (or the path of one video). Any set of overlapping JPG, PNG or BMP pictures works, and they may differ in size. EXIF is optional: without it the focal length is estimated from the pictures (add `--focal35 <mm>` if you know the 35 mm equivalent). Results from an earlier photo set in `Resources/` (Features, Matches, Geometry, Pose, Triangulation, BundleAdjustment, Sparse) are deleted first. The trained model is `Resources/GaussianSplatting/point_cloud.ply` (the whole scene, background included) and `point_cloud_object.ply` (the photographed object alone, cropped to where the cameras point). The viewer shows the object-only model by default. `--mode gs-analyze` reports where a model's Gaussians are and writes the object-only file for an existing model.

### Videos

```powershell
.\x64\Release\CppSuperPoint.exe --mode full --video "C:\path\to\clip.mp4"
```

`--images` and `--video` take a video file, a photo folder, or a folder with both. The app reads and prints the resolution (4K, 1080p, ...), frame rate, length, codec, rotation and, when the camera stored them, its make, model and lens. It then divides the video into equal time slices, keeps the sharpest frame of each at full resolution in `Resources/VideoFrames`, and runs the same pipeline on them. An unchanged video is not extracted again.

| Option | Effect |
| --- | --- |
| (none) | 2 frames per second, between 40 and 120 per video. Several videos share the 120, but each gets at least 40 |
| `--frames 80` | 80 frames per video |
| `--video-fps 3` | 3 frames per second of video |

Matching time grows with the square of the number of frames. MP4 and MOV (H.264, HEVC) are decoded by Windows; formats it cannot open are converted with `ffmpeg` when that is installed. Film slowly around the object, keep it in view, and avoid zooming: all frames share one focal length. Aim for 60 to 120 frames: with too few, neighbouring frames overlap too little and some cameras cannot be placed. HDR video is accepted, but its colours may look pale.

### Smooth or hard workload

The pipeline can share the GPU with your other programs, or take all of it:

| Option | Effect |
| --- | --- |
| `--workload smooth` (default) | The PC stays usable. GPU work is cut into slices of about 5 ms, with low priority and short pauses. When the mouse and keyboard are unused for 30 seconds, the pauses stop and it runs at nearly full speed. |
| `--workload hard` | Everything for the pipeline. Fastest, but other programs may stutter. |

The slices are measured on the graphics card in use, so a slower card automatically gets smaller ones. The results have the same quality in both modes. In code, `Settings::workload` can be changed at any time, also during a run.

Measured on an RX 6650 XT, with a small test program that draws 60 times per second:

| | Smooth | Hard |
| --- | --- | --- |
| Frames that came too late during splat training | 0% | 100% |
| Time per training step | about 62 ms | about 46 ms |

The program also adapts to the video memory that is free at the start:

- Splat training switches to a memory-saving layout when needed (photos stay in RAM, temporary buffers are freed). Quality is unchanged. If it still does not fit, it prints a warning and a `GS_MAX_GAUSSIANS` value that fits.
- SuperPoint uses smaller tiles. This can change the detected keypoints slightly.
- Graphics cards without subgroups of at least 16 threads cannot train or show splats. The pipeline says so at the start and stops after the sparse reconstruction.

## What's New

Everything after SuperPoint and SuperGlue is new in this update: the full Structure-from-Motion back end, 3D Gaussian splatting, a 3D viewer, video input and a one-command pipeline. On the 102-photo test set (a fossil ammonite on a stand), the pipeline places 101 of 102 cameras at 0.67 px mean reprojection error, and the trained splat scores 18.66 dB PSNR on held-out photos.

On 102 video frames of a car, with no EXIF and 26 slightly different sizes, it estimates a 37 mm lens (35 mm equivalent) and places 101 cameras at 1.1 px RMS; the splat scores 23.28 dB PSNR on held-out frames.

On a 10-second 1080p test clip made from those car frames, the default 40 frames went from video to splat in 9 minutes (Release build, 7,000 iterations): 33 of 40 cameras placed, 18.46 dB PSNR. The clip jumps between viewpoints, so it needs more frames than the default.

### New modes

| Mode | Command | What it does |
|---|---|---|
| 4 | `--mode geometry` | Geometric verification: 8-point fundamental matrix with GPU RANSAC, Sampson error |
| 5 | `--mode pose` | Relative pose per pair from F and the focal length (EXIF, `--focal35`, or estimated), refined by robust least squares |
| 6 | `--mode triangulation` | Chains pairwise poses and triangulates multi-view tracks on the GPU |
| 7 | `--mode ba` | Bundle adjustment of all cameras and points (Levenberg-Marquardt, Cauchy loss, outlier rounds) |
| 8 | `--mode sparse` | Incremental reconstruction: best starting pair, then PnP registration, triangulation and bundle adjustment as the model grows |
| 9 | `--mode viewer` | 3D viewer: points, camera frustums, look through any photo, colour by error, Gaussian splats |
| 10 | `--mode gs` | 3D Gaussian splatting training in GLSL compute shaders (no CUDA) |
| 11 | `--mode full` | Runs modes 1, 4, 5, 8 and 10 on photos or videos, then opens the viewer |
| — | `--mode gs-analyze` | Reports where a model's Gaussians are and writes the object-only model |
| — | `--mode gs-check` | Checks the training gradients against numerical derivatives |

`--images <path>` (or `--video <path>`) sets the photo folder or video for any mode that reads photos. `--focal35 <mm>` sets the focal length instead of reading or estimating it.

### Gaussian splatting

- Full training loop on the GPU: tile-based forward and backward rasterizer, GPU radix sort, Adam, L1 + SSIM loss, spherical harmonics up to degree 3, densification (clone and split), pruning and opacity resets. 19 `GS_*` compute shaders; works on AMD GPUs without float atomics.
- The background starts as Gaussians seeded along photo pixel rays, coloured by those pixels.
- Saving drops Gaussians no camera sees and nearly transparent ones, and writes two models: `point_cloud.ply` (whole scene) and `point_cloud_object.ply` (only the photographed object, cropped to where the cameras point).
- Every 8th photo is held out; test renders and scores go to `test_<iteration>/`.
- The main settings can be changed without rebuilding, through environment variables: `GS_ITERATIONS`, `GS_MAX_SIDE`, `GS_LAMBDA_DSSIM`, `GS_DENSIFY_GRAD`, `GS_DENSIFY_UNTIL`, `GS_MIN_OPACITY`, `GS_OPACITY_RESET`, `GS_SH_DEGREE`, `GS_MAX_GAUSSIANS`, `GS_POSITION_LR`, `GS_BACKGROUND` (0 = off), `GS_PROFILE`, and for the object crop `GS_CROP_SCALE`, `GS_CROP_MIN_OPACITY`, `GS_CROP_MAX_SIZE`. Each run prints the settings it used.

### Other changes

- **Video input:** videos, or folders mixing videos and photos, work in every mode that reads photos. The sharpest frame of each time slice is used; see [Videos](#videos).
- **Focal length:** read from EXIF when present. Otherwise it is estimated: candidate focal lengths are tested on the verified pairs, the best one starts the reconstruction, and bundle adjustment refines it with the cameras. The poses are rebuilt if it moves by more than 2%.
- **Mixed photo sizes:** every stage handles photos of different sizes and orientations in one set.
- **Matching:** every pair of photos is matched by default (`matchAllPairs`), so photos from different camera orbits are linked; saved features are reused instead of re-running SuperPoint (`reuseFeatures`). The window keeps responding during long runs.
- **Pose:** each pair's pose is refined after the initial estimate, which cut two-view reprojection error from 6–270 px to 0.3 px.

### Bug fixes

- Wrong intrinsics when width and height are rounded to multiples of 8 separately.
- Geometry summary that always reported every pair as accepted.
- Triangulated two-view points placed on the first camera's ray instead of between both rays.
- Stale pose files from earlier runs read by later stages.
- Photos whose size differed from the first one were skipped.
- One wrong match between two feature tracks discarded both tracks, which could stall the reconstruction on densely matched photos.
- A photo that failed to register early was never tried again.
- GPU shader programs leaked by Gaussian splatting when training stopped early.
- Pseudo-label mode (2) aborted in Debug builds.
- Detector training (mode 3) could not start: its 7 `SPT_*` shaders were missing. Its default learning rate is now 1e-5, because 1e-4 made the pretrained detector worse.
- Crash (`GImGui was nullptr`) when clicking the window during training or matching.

### Timing (102 photos, Debug build)

About 80 minutes from photos to splats: feature detection ~26 min, matching all 5,151 pairs 14 min, geometry, pose and sparse reconstruction about 4 min, training 38 min for 30,000 iterations (about 6.5 min for 7,000). The Release build is faster.

## Reference Images

Refer to the [`ReferenceImages`](./ReferenceImages/) folder for a diagram of the SuperPoint architecture.

## References

- [SuperPoint — DeTone et al. (2018)](https://arxiv.org/abs/1712.07629)
- [SuperGlue — Sarlin et al. (2020)](https://arxiv.org/abs/1911.11763)
- [3D Gaussian Splatting — Kerbl et al. (2023)](https://arxiv.org/abs/2308.04079)

## Author

**Becem Mhamdi**

[GitHub](https://github.com/becem2)

---

<p align="center">
  <i>He who spares the wicked, harms the good.</i>
</p>
