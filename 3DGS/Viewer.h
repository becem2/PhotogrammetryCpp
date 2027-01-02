#pragma once

#include <glad.h>
#include <glfw3.h>

// Interactive 3D viewer for a sparse model (sparse.bin written by the
// triangulation, bundle adjustment or sparse reconstruction modes).
//
// Shows the coloured point cloud and every registered camera as a frustum.
// Left drag orbits, right or middle drag pans, the wheel zooms, F frames the
// model, and Esc closes the window. The ImGui panel switches between the
// three saved models, colours points by reprojection error and can look
// through any camera.
//
// Runs its own render loop and destroys the window when it returns.
bool runViewerMode(GLFWwindow* window);
