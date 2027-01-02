# 3DGS: Photogrammetry Pipeline

<p align="center">
  <strong>From photos or a video to a 3D Gaussian splat, written from scratch in C++, OpenGL and GLSL.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Status-In%20Development-yellow?style=flat-square" />
  <img src="https://img.shields.io/badge/Pipeline-8%2F8%20Steps-brightgreen?style=flat-square" />
</p>

## About

This is a personal project aimed at recreating a fully functional photogrammetry pipeline from scratch, implementing its core algorithms in **C++, OpenGL and GLSL**.

The project follows an algorithmic reverse-engineering approach: studying existing research papers and reference implementations, understanding their underlying mathematics and computational architectures, and reimplementing them without relying on CUDA or high-level deep learning frameworks.

The pipeline is built around four major components:

- **SuperPoint**: feature detection and description.
- **SuperGlue**: feature matching.
- **Structure from Motion (SfM)**: camera poses and sparse reconstruction.
- **3D Gaussian Splatting**: 3D scene reconstruction and rendering.

## Contents

- [Pipeline overview](#pipeline-overview)
- [Steps and tasks](#steps-and-tasks)
- [Usage](#usage)
- [All modes](#all-modes)
- [Settings](#settings)
- [Training the SuperPoint detector](#training-the-superpoint-detector-optional)
- [Results and timing](#results-and-timing)
- [What's new](#whats-new)
- [Build](#build)

## Pipeline overview

```mermaid
flowchart TD
    A[Photos or videos] --> B[1. Prepare the input]
    B --> C[2. SuperPoint: keypoints and descriptors]
    C --> D[3. SuperGlue: matches]
    D --> E[4. Geometric verification]
    E --> F[5. Camera poses]
    F --> G[6. Sparse reconstruction and bundle adjustment]
    G --> H[7. 3D Gaussian splatting]
    H --> I[8. 3D viewer]
```

`--mode full` runs all eight steps in this order. Each step writes its results to a folder in `3DGS/Resources/`, and the next step reads them, so every step can also be run alone.

| Step | Mode that runs it alone | Stage shown by the full run | Runs on | Output in `Resources/` |
|---|---|---|---|---|
| 1. Prepare the input | (part of every mode that reads photos) | before stage 1 | CPU, video decoder | `VideoFrames/` (videos only) |
| 2. SuperPoint | 1 | 1 of 5 | GPU | `Features/<photo>_superpoint.bin` |
| 3. SuperGlue | 1 | 1 of 5 | GPU | `Matches/<a>_<b>_superglue.bin` |
| 4. Geometric verification | 4 | 2 of 5 | GPU | `Geometry/<a>_<b>_fundamental.bin` |
| 5. Camera poses | 5 | 3 of 5 | GPU + CPU | `Pose/<a>_<b>_pose.bin` |
| 6. Sparse reconstruction | 8 | 4 of 5 | CPU | `Sparse/sparse.bin`, `points.ply`, `cameras.ply` |
| 7. Gaussian splatting | 10 | 5 of 5 | GPU | `GaussianSplatting/point_cloud.ply`, `point_cloud_object.ply` |
| 8. 3D viewer | 9 | opens at the end | GPU | (screen) |

## Steps and tasks

### Step 1: Prepare the input

Code: `Video.cpp`, `Exif.cpp`, `Function.cpp`, `FullPipeline.cpp`

- [x] Accept a photo folder (JPG, PNG, BMP), a video file, or a folder with both
- [x] Read a video's resolution, frame rate, length, codec and rotation, and its camera data when stored
- [x] Divide each video into equal time slices and save the sharpest frame of each at full resolution
- [x] Reuse the saved frames when the video and the options have not changed
- [x] Convert formats Windows cannot decode with `ffmpeg`, when it is installed
- [x] Check that there are at least 3 photos, and that the graphics card can train splats
- [x] Delete the stage results of an earlier photo set (full run only)

### Step 2: Detect features with SuperPoint

Code: `SuperPoint.cpp`, `TiledExtractor.cpp`, shaders `RGB2Gray`, `ToTensor`, `SP_*`

- [x] Scale each photo so its longer side is at most 4096 px; photos may differ in size and orientation
- [x] Run the network on overlapping tiles of 1600 x 1200, or smaller ones when little video memory is free
- [x] Run the encoder, the detector head and the descriptor head in compute shaders
- [x] Keep local maxima only (non-maximum suppression), then apply the score threshold and remove the border
- [x] Sample one normalized 256-value descriptor per keypoint
- [x] Merge the tiles and keep the best 8192 keypoints per photo
- [x] Reuse saved features when mode 1 is run again on the same photos

### Step 3: Match features with SuperGlue

Code: `SuperGlue.cpp`, shaders `SG_*`

- [x] Compare every photo with every other one, so photos from different orbits are linked
- [x] Take the best 1024 keypoints of each photo
- [x] Encode keypoint positions and scores into the descriptors
- [x] Run the 18 attention layers, alternating within one photo and across both
- [x] Solve the assignment with 100 Sinkhorn iterations
- [x] Keep mutual matches with a confidence above 0.2
- [x] Save a side-by-side match picture per pair in `Visualizations/` (mode 1 only; the full run skips them)

### Step 4: Verify the geometry of each pair

Code: `Geometry.cpp`, shaders `GE_Normalize`, `GE_Hypothesis`, `GE_Score`, `GE_Refit`

- [x] Normalize the points (Hartley)
- [x] Create 256 RANSAC hypotheses of the fundamental matrix with the 8-point algorithm
- [x] Score them with the Sampson distance, with a 2 px limit
- [x] Fit the best one again on all its inliers and enforce rank 2
- [x] Reject pairs with fewer than 8 inliers

### Step 5: Estimate the camera poses

Code: `PoseEstimation.cpp`, shaders `GE_EssentialPose`, `GE_Cheirality`, `GE_SelectPose`

- [x] Take the focal length from `--focal35`, otherwise from EXIF
- [x] Without either, estimate it: test 32 focal lengths from 15 to 200 mm on the best pairs and keep the one that fits
- [x] Turn the fundamental matrix into the essential matrix and its four possible poses
- [x] Choose the pose that puts the points in front of both cameras
- [x] Refine rotation and translation direction with Levenberg-Marquardt and a Cauchy loss
- [x] Triangulate the verified matches of the pair

### Step 6: Build the sparse 3D model

Code: `SparseReconstruction.cpp`, `BundleAdjustment.cpp`

- [x] Join the pairwise matches into feature tracks across many photos
- [x] Start from a pair with many verified points and a wide enough viewing angle
- [x] Add the photo that sees the most known points: rotation from a pairwise pose, translation with RANSAC, then refine all 6 values (PnP)
- [x] Add its observations to existing points and triangulate new ones
- [x] Run a short bundle adjustment each time the model has grown by about 20%
- [x] Try photos that failed again once more of the model is known
- [x] Run the final bundle adjustment: 3 rounds of optimization and outlier removal
- [x] When the focal length was estimated, refine it with the cameras, and rebuild the model if it changed by 2% or more (at most 3 passes)
- [x] Colour the points from the photos and save the model

### Step 7: Train the 3D Gaussian splats

Code: `GaussianSplatting.cpp`, shaders `GS_*` (18 compute shaders and one shared file)

- [x] Load the photos at up to 1600 px and hold out every 8th one for testing
- [x] Choose the normal or the memory-saving layout from the free video memory
- [x] Create one Gaussian per sparse point, plus up to 100,000 background Gaussians along photo pixel rays
- [x] Render a photo's view: project the Gaussians, sort them per tile with a GPU radix sort, and blend them front to back
- [x] Compute the loss (L1 + SSIM) and its gradients
- [x] Update all parameters with Adam; raise the spherical harmonics degree step by step up to 3
- [x] Clone, split and prune Gaussians every 100 iterations, from 500 to 15,000
- [x] Reset the opacities every 3,000 iterations until 15,000
- [x] Repeat for 30,000 iterations, with a live preview next to the photo and a saved model at 7,000
- [x] Measure PSNR on the held-out photos and save the test renders in `test_<iteration>/`
- [x] Remove unseen and transparent Gaussians, then save the whole scene and the object alone

### Step 8: View the result

Code: `Viewer.cpp`

- [x] Show the sparse points, the camera frustums and the camera path
- [x] Show the trained splats: the object alone, or with the background
- [x] Look through any photo's camera
- [x] Colour the points by reprojection error
- [x] Switch between the models of modes 6, 7 and 8

Controls: left drag orbits, right or middle drag pans, the wheel zooms, `F` frames the model, `[` and `]` step through the cameras, `Esc` closes.

### Across all steps

Code: `Gpu.cpp`, `ComputeShader.cpp`

- [x] Cut GPU work into short slices so the PC stays usable (`--workload smooth`)
- [x] Give everything to the pipeline on request (`--workload hard`)
- [x] Adapt to the free video memory
- [x] Stop after step 6 with a clear message when the graphics card cannot train splats

### Next

- [ ] Choose the smooth or hard workload inside the viewer
- [ ] Choose full or low quality inside the viewer

## Usage

Run from the `3DGS/` folder, because the program looks for `Resources/` there.

**Photos:**

```powershell
..\x64\Release\3DGS.exe --mode full --images "C:\path\to\photos"
```

**Video:**

```powershell
..\x64\Release\3DGS.exe --mode full --video "C:\path\to\clip.mp4"
```

Without arguments, the program shows a menu: choose 11 and type the folder, or the path of one video.

> **Note:** a full run deletes the files of the previous photo set in `Features`, `Matches`, `Geometry`, `Pose`, `Triangulation`, `BundleAdjustment` and `Sparse`, and training overwrites the last splat model. Copy them first if you want to keep them.

### One step at a time

Use the same `--images` path each time, and run the modes in this order:

```powershell
..\x64\Release\3DGS.exe --mode feature  --images "C:\path\to\photos"
..\x64\Release\3DGS.exe --mode geometry
..\x64\Release\3DGS.exe --mode pose     --images "C:\path\to\photos"
..\x64\Release\3DGS.exe --mode sparse   --images "C:\path\to\photos"
..\x64\Release\3DGS.exe --mode gs       --images "C:\path\to\photos"
..\x64\Release\3DGS.exe --mode viewer
```

Single modes do not delete older results. Before changing to another photo set, empty the folders listed in the note above.

### Tips for good input

- Take overlapping photos all around the object, or film slowly around it, and keep it in view.
- Avoid zooming in a video: all frames share one focal length.
- Aim for 60 to 120 video frames. With too few, neighbouring frames overlap too little and some cameras cannot be placed.
- Matching time grows with the square of the number of photos.
- HDR video is accepted, but its colours may look pale.

## All modes

| Mode | Command | What it does |
|---|---|---|
| 1 | `--mode feature` | Steps 2 and 3: SuperPoint and SuperGlue |
| 2 | `--mode pseudo` | Creates training labels for SuperPoint |
| 3 | `--mode training` | Trains the SuperPoint detector head |
| 4 | `--mode geometry` | Step 4: geometric verification |
| 5 | `--mode pose` | Step 5: camera pose of every pair |
| 6 | `--mode triangulation` | Alternative to step 6: chains the pairwise poses and triangulates all tracks on the GPU |
| 7 | `--mode ba` | Bundle adjustment of the model from mode 6 |
| 8 | `--mode sparse` | Step 6: incremental reconstruction, with its own bundle adjustment |
| 9 | `--mode viewer` | Step 8: 3D viewer |
| 10 | `--mode gs` | Step 7: Gaussian splatting |
| 11 | `--mode full` | The whole pipeline: modes 1, 4, 5, 8 and 10, then the viewer |
| - | `--mode gs-analyze` | Reports where a model's Gaussians are and writes the object-only model |
| - | `--mode gs-check` | Checks the training gradients against numerical derivatives |

Modes 6 and 7 are a simpler, separate route and are **not** part of the full run. Mode 8 replaces both.

## Settings

### Command line

| Option | Effect |
|---|---|
| `--images <path>`, `--video <path>`, `--input <path>` | Photo folder, video file, or folder with both (all three are the same option) |
| `--focal35 <mm>` | Focal length of all photos (35 mm equivalent), instead of reading or estimating it |
| `--frames <n>` | Number of frames per video |
| `--video-fps <n>` | Frames per second of video |
| `--workload smooth` or `hard` | How much of the PC the pipeline may use |

Without `--frames` or `--video-fps`, the program takes 2 frames per second, between 40 and 120 per video. Several videos share the 120, but each gets at least 40.

### Gaussian splatting

These can be changed without rebuilding, as environment variables. Each run prints the values it uses. For example, a quick test run:

```powershell
$env:GS_ITERATIONS = "7000"
..\x64\Release\3DGS.exe --mode full --images "C:\path\to\photos"
```

| Variable | Default | Effect |
|---|---|---|
| `GS_ITERATIONS` | 30000 | Training length |
| `GS_MAX_SIDE` | 1600 | Longer side of the training photos in pixels |
| `GS_MAX_GAUSSIANS` | 3000000 | Largest number of Gaussians |
| `GS_SH_DEGREE` | 3 | Detail of view-dependent colour (0 to 3) |
| `GS_LAMBDA_DSSIM` | 0.2 | Weight of SSIM against L1 |
| `GS_POSITION_LR` | 0.00016 | Learning rate of the positions |
| `GS_DENSIFY_GRAD` | 0.0002 | Lower values create more Gaussians |
| `GS_DENSIFY_UNTIL` | 15000 | Last iteration that adds or removes Gaussians |
| `GS_MIN_OPACITY` | 0.005 | Gaussians below this are removed |
| `GS_OPACITY_RESET` | 3000 | Iterations between opacity resets |
| `GS_BACKGROUND` | 100000 | Background Gaussians at the start (0 = off) |
| `GS_CROP_SCALE` | 1.25 | Size of the object crop |
| `GS_CROP_MIN_OPACITY` | 0.02 | Object crop: drops Gaussians more transparent than this |
| `GS_CROP_MAX_SIZE` | 0.5 | Object crop: drops Gaussians larger than this share of the crop radius |
| `GS_PROFILE` | off | `1` prints the time of each training stage |

### In the code

`Settings.h` holds the folders, the tile size, the number of keypoints, `matchAllPairs` (every pair, or only the next few neighbours) and `reuseFeatures`.

### Smooth or hard workload

| Option | Effect |
|---|---|
| `--workload smooth` (default) | The PC stays usable. GPU work is cut into slices of about 5 ms, with low priority and short pauses. When the mouse and keyboard are unused for 30 seconds, the pauses stop and it runs at nearly full speed. |
| `--workload hard` | Everything for the pipeline. Fastest, but other programs may stutter. |

The slices are measured on the graphics card in use, so a slower card automatically gets smaller ones. The results have the same quality in both modes. In code, `Settings::workload` can be changed at any time, also during a run.

Measured on an RX 6650 XT, with a small test program that draws 60 times per second:

| | Smooth | Hard |
|---|---|---|
| Frames that came too late during splat training | 0% | 100% |
| Time per training step | about 62 ms | about 46 ms |

The program also adapts to the video memory that is free at the start:

- Splat training switches to a memory-saving layout when needed (photos stay in RAM, temporary buffers are freed). Quality is unchanged. If it still does not fit, it prints a warning and a `GS_MAX_GAUSSIANS` value that fits.
- SuperPoint uses smaller tiles. This can change the detected keypoints slightly.
- Graphics cards without subgroups of at least 16 threads cannot train or show splats. The pipeline says so at the start and stops after the sparse reconstruction.

## Training the SuperPoint detector (optional)

The pipeline works with the supplied weights. To adapt the detector to your own kind of photos:

- [x] **Mode 2, create the labels:** take 4 crops per photo from `Resources/TrainingImages/`, average the detector's answer over 50 random warps of each (homographic adaptation), and save the labels in `Resources/PseudoLabels/`
- [x] **Mode 3, train:** train only the detector head, on the GPU, for 10 epochs, and save the best weights as `Resources/Weights/weights_trained.bin`

```powershell
..\x64\Release\3DGS.exe --mode pseudo "C:\path\to\training\photos"
..\x64\Release\3DGS.exe --mode training
```

Step 2 uses `weights_trained.bin` automatically as soon as it exists. Delete or rename it to go back to the supplied weights.

## Results and timing

| Input | Cameras placed | Reprojection error | PSNR on held-out photos |
|---|---|---|---|
| 102 photos of a fossil ammonite on a stand | 101 of 102 | 0.67 px mean | 18.66 dB |
| 102 video frames of a car, no EXIF, 26 slightly different sizes | 101 of 102 | 1.1 px RMS | 23.28 dB |
| 10-second 1080p clip made from the car frames, 40 frames, 7,000 iterations | 33 of 40 | - | 18.46 dB |

The clip jumps between viewpoints, so it needs more frames than the default. It took 9 minutes from video to splat (Release build, before the smooth workload existed; smooth mode is slower).

For the 102 ammonite photos, a Debug build without the smooth workload took about 80 minutes: feature detection about 26 minutes, matching all 5,151 pairs 14 minutes, geometry, poses and sparse reconstruction about 4 minutes, and training 38 minutes for 30,000 iterations (about 6.5 minutes for 7,000). The Release build is faster.

## What's new

- **Name:** the application is now called 3DGS. It was LearnOpenGL / CppSuperPoint before.
- **Workload:** smooth and hard GPU modes, and automatic adaptation to the video memory.
- **Video input:** videos, or folders mixing videos and photos, work in every mode that reads photos.
- **Focal length:** estimated and refined from the photos when there is no EXIF.
- **Mixed photo sizes:** every step handles photos of different sizes and orientations in one set.
- **Matching:** every pair of photos is matched by default, and saved features are reused.
- **Structure from Motion, Gaussian splatting, the 3D viewer and the one-command pipeline:** everything after SuperGlue.
- **Poses:** each pair's pose is refined after the first estimate, which cut the two-view reprojection error from 6-270 px to 0.3 px.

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

## Build

1. Put the external libraries in `C:\ThirdPartyLibraries`:
   - `Include\`: `glad.h`, `glfw3.h`, `stb_image_write.h`, and the folders `KHR`, `glm` and `imgui` (with the ImGui source files and its GLFW and OpenGL 3 backends)
   - `Libs\`: `glfw3.lib` and `assimp-vc145-mt.lib` (the project links Assimp, but the code does not use it)
2. Open `3DGS.slnx` in Visual Studio 2026.
3. Choose **Release** and **x64**, and build. The program is written to `x64\Release\3DGS.exe`.

The project finds the ImGui source files through a relative path. If Visual Studio reports them as missing because your copy is in another location, correct their paths in `3DGS.vcxproj`.

| Part | Used for |
|---|---|
| C++20, Visual Studio 2026 | The application |
| OpenGL 4.3+, GLSL compute shaders | All GPU work |
| GLFW, GLAD, ImGui, GLM | Window, OpenGL loading, interface, viewer mathematics |
| stb_image | Reading photos |
| Windows Media Foundation | Video decoding (part of Windows) |
| ffmpeg (optional) | Video formats Windows cannot decode |

Developed on an AMD Ryzen 5 5600X with a Radeon RX 6650 XT and 16 GB of RAM. Other graphics cards have not been tested yet.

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
