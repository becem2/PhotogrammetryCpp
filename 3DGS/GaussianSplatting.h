#pragma once

#include <glad.h>
#include <glfw3.h>

#include <cstddef>
#include <chrono>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

// 3D Gaussian Splatting (Kerbl et al. 2023) on OpenGL 4.3 compute shaders.
//
// Every Gaussian has 59 floats: position, log scale, rotation quaternion
// (w, x, y, z), opacity logit and 16 RGB spherical-harmonic coefficients
// (degree 3). See Resources/Shaders/GS_Common.glsl.txt for the layout.
constexpr int kGaussianStride = 59;

// A pinhole camera in the computer-vision convention of the sparse model:
// x_cam = R x_world + t, x right, y down, z forward, pixel centres at integers.
struct GaussianCamera
{
    float R[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };   // row-major
    float t[3] = {};
    float fx = 1.0f, fy = 1.0f, cx = 0.0f, cy = 0.0f;
    int width = 0;
    int height = 0;
};

// Grow-only shader storage buffer. ensure() discards the contents when it
// has to reallocate. Owns the GL buffer: it is deleted with the object, so the
// object must not outlive the GL context.
struct GpuBuffer
{
    GLuint id = 0;
    size_t capacity = 0;

    GpuBuffer() = default;
    ~GpuBuffer() { release(); }
    GpuBuffer(GpuBuffer&& other) noexcept
        : id(std::exchange(other.id, 0)), capacity(std::exchange(other.capacity, 0)) {}
    GpuBuffer& operator=(GpuBuffer&& other) noexcept
    {
        std::swap(id, other.id);
        std::swap(capacity, other.capacity);
        return *this;
    }

    void ensure(size_t bytes);
    void release();
};

// Tile-based differentiable rasterizer: projection, per-tile radix sort,
// front-to-back blending, and the matching backward passes.
class GaussianRasterizer
{
public:
    GaussianRasterizer() = default;
    ~GaussianRasterizer() { release(); }
    GaussianRasterizer(const GaussianRasterizer&) = delete;
    GaussianRasterizer& operator=(const GaussianRasterizer&) = delete;

    bool initialize();
    void release();

    // Renders count Gaussians from params (kGaussianStride floats each).
    // The image is 3 floats per pixel, row-major, in imageBuffer().
    void forward(GLuint params, uint32_t count, const GaussianCamera& camera, int shDegree, const float background[3]);

    // Gradients for the last forward() call. gradImage holds dL/dimage
    // (3 floats per pixel); gradParams receives dL/dparams. When stats is
    // non-zero, the densification statistics are accumulated into it
    // (vec4 per Gaussian: gradient-norm sum, view count, max radius).
    void backward(GLuint params, uint32_t count, const GaussianCamera& camera, int shDegree, const float background[3],
        GLuint gradImage, GLuint gradParams, GLuint stats);

    // In-place exclusive prefix sum of count uints.
    void exclusiveScan(GLuint buffer, uint32_t count, int level = 0);

    // Draws the last image letterboxed into the current framebuffer. When
    // targets is non-zero, the photo at targetOffset is shown to its right.
    void present(int framebufferWidth, int framebufferHeight, GLuint targets = 0, uint32_t targetOffset = 0);

    GLuint imageBuffer() const { return image.id; }
    uint32_t listSize() const { return lastListSize; }

    // Splats closer than nearPlane are culled; depth keys span [near, far].
    float nearPlane = 0.01f;
    float farPlane = 1000.0f;

    // Skip threshold and splat extent. The defaults match the reference
    // rasterizer; the gradient check turns both cut-offs off.
    float minAlpha = 1.0f / 255.0f;
    float radiusSigma = 3.0f;

    // Optional stage timing (glFinish after every stage, so it slows things down).
    bool profiling = false;
    std::vector<std::pair<std::string, double>> stageMs;
    void mark(const char* stage);

private:
    void sortKeys(uint32_t count);
    void setCameraUniforms(GLuint program, uint32_t count, const GaussianCamera& camera, int shDegree);

    GLuint preprocess = 0, duplicate = 0, scanBlocks = 0, scanAdd = 0, radixHistogram = 0, radixScatter = 0;
    GLuint tileRanges = 0, renderForward = 0, renderBackward = 0, backwardProjection = 0;
    GLuint displayProgram = 0, displayVao = 0;

    GpuBuffer splats, tileCounts, keysA, valuesA, keysB, valuesB, histogram, ranges;
    GpuBuffer image, finalT, lastContributor, grad2D;
    std::vector<GpuBuffer> scanSums = std::vector<GpuBuffer>(8);

    int width = 0, height = 0, tilesX = 0, tilesY = 0;
    uint32_t depthBits = 20;
    uint32_t lastListSize = 0;
};

// Compiles Resources/Shaders/<name> with the subgroup extensions and
// GS_Common.glsl.txt prepended. Returns 0 on failure.
GLuint compileGaussianShader(const std::string& name);

// Standard 3DGS PLY layout (x y z nx ny nz f_dc_0..2 f_rest_0..44 opacity
// scale_0..2 rot_0..3), binary little endian.
bool saveGaussianPly(const std::string& path, const std::vector<float>& params, size_t count);
bool loadGaussianPly(const std::string& path, std::vector<float>& params, size_t& count);

// Mode 10: trains Gaussians from the sparse model and the photos, writing
// Resources/GaussianSplatting/point_cloud.ply and test-view comparisons.
bool runGaussianSplattingMode(GLFWwindow* window);

// Hidden mode (--mode gs-check): compares the GPU gradients with finite
// differences of the loss on a small random scene.
bool runGaussianGradientCheck();

// Where the photographed subject is: the point the cameras look at and a
// radius that holds the sparse points near it. Used to crop the trained
// Gaussians to the object.
struct SparseModel;
struct ObjectRegion
{
    float centre[3] = {};
    float radius = 0.0f;
    float cameraDistance = 0.0f;   // median camera distance from the centre
    bool valid = false;
};
bool estimateObjectRegion(const SparseModel& model, ObjectRegion& region, bool verbose);
bool cropGaussiansToRegion(const std::vector<float>& params, size_t count, const ObjectRegion& region,
    std::vector<float>& kept, size_t& keptCount);

// --mode gs-analyze: where the trained Gaussians sit relative to the object.
bool runGaussianAnalysis();
