# 3DGS: Photogrammetry Pipeline

<p align="center">
  <strong>From photos or a video to a 3D Gaussian splat, written from scratch in C++, OpenGL and GLSL.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Status-In%20Development-yellow?style=flat-square" />
  <img src="https://img.shields.io/badge/Pipeline-8%2F8%20Steps-brightgreen?style=flat-square" />
</p>

## About

This is a personal project aimed at recreating a fully functional photogrammetry pipeline from scratch, without CUDA or deep learning frameworks. I study the research papers and reference implementations, work through their mathematics, and reimplement them in C++ and GLSL compute shaders.

## Pipeline

- [x] **1. Input:** load the photos, or extract the sharpest frames of a video
- [x] **2. SuperPoint:** detect and describe keypoints
- [x] **3. SuperGlue:** match the keypoints between photos
- [x] **4. Geometric verification:** remove wrong matches with RANSAC
- [x] **5. Camera poses:** estimate how the camera moved between photos
- [x] **6. Sparse reconstruction:** place all cameras and 3D points, refined by bundle adjustment
- [x] **7. 3D Gaussian Splatting:** train the splats on the photos
- [x] **8. 3D viewer:** explore the result

## Usage

Run from the `3DGS/` folder:

```powershell
..\x64\Release\3DGS.exe --mode full --images "C:\path\to\photos"
```

For a video, use `--video "C:\path\to\clip.mp4"` instead of `--images`. Without arguments, a menu lets you run the full pipeline or a single step. The PC stays usable during a run; add `--workload hard` to use its full power.

The result is saved in `3DGS/Resources/GaussianSplatting/`.

## Tech Stack

- C++20, Visual Studio 2026
- OpenGL 4.3+ and GLSL compute shaders
- GLFW, GLAD, GLM, ImGui, stb_image
- Windows Media Foundation (video decoding)

Developed on an AMD Ryzen 5 5600X and a Radeon RX 6650 XT.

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
