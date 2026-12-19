#pragma once

struct GLFWwindow;

// Mode 11: photos in, 3D Gaussian splats out.
//
// Runs, in order, on the photos in Settings::imageFolder:
//   1. feature detection and matching   (mode 1)
//   2. geometric verification           (mode 4)
//   3. relative camera poses            (mode 5)
//   4. incremental sparse reconstruction (mode 8)
//   5. 3D Gaussian splatting training   (mode 10)
//
// Results left in Resources/ by an earlier photo set are deleted first
// (Features, Matches, Geometry, Pose, Triangulation, BundleAdjustment, Sparse),
// because the later stages read every file in those folders.
// Stops at the first stage that fails and says which one.
bool runFullPipelineMode(GLFWwindow* window);
