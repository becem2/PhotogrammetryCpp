#pragma once

#include <glad.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ComputeShader.h"
#include "SuperPoint.h"


//-----------Configuration---------//

struct TriangulationConfig
{
    // A track is rejected when any of its observations reprojects further
    // than this (network pixels).
    float maxReprojectionError = 4.0f;

    // A track is rejected when no two of its rays meet at more than this
    // angle (degrees): small angles give unreliable depth.
    float minTriangulationAngle = 1.5f;

    // Two pairs sharing a camera need this many common features to transfer
    // the scale from one pairwise pose to the next.
    int minScaleFeatures = 10;

    // Sample the source photos to give every point a colour (slower).
    bool colorize = true;

    std::string shaderDirectory = "Resources/Shaders/";

    bool verbose = true;
};


//-----------Sparse model---------//

// World-to-camera pose: X_camera = R * X_world + t. Intrinsics in keypoint
// (network) pixels.
struct SparseCamera
{
    std::string name;

    float fx = 0.0f;
    float fy = 0.0f;
    float cx = 0.0f;
    float cy = 0.0f;

    float R[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };   // row-major
    float t[3] = {};

    bool registered = false;
};

struct TrackObservation
{
    uint32_t camera = 0;     // index into SparseModel::cameras
    uint32_t feature = 0;    // keypoint index in that camera's feature file
};

struct SparsePoint
{
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    uint8_t r = 200;
    uint8_t g = 200;
    uint8_t b = 200;

    float meanError = 0.0f;   // mean reprojection error, network pixels

    std::vector<TrackObservation> observations;
};

struct SparseModel
{
    std::vector<SparseCamera> cameras;
    std::vector<SparsePoint> points;
};


//-----------GPU input / output---------//

// One observation as the shader reads it (std430: 16 bytes).
struct GpuObservation
{
    float x = 0.0f;
    float y = 0.0f;
    uint32_t camera = 0;
    uint32_t padding = 0;
};

// One track result as the shader writes it (std430: 32 bytes).
struct GpuTrackResult
{
    float x, y, z, valid;
    float meanError, maxError, maxAngle;
    float reason;    // 0 kept, 1 at infinity, 2 behind a camera, 3 reprojection error, 4 angle
};


//-----------Triangulator (OpenGL compute pipeline)---------//
//
// Stage 3: multi-view triangulation. One shader invocation per track builds
// the linear (DLT) system of all its observations, solves it with a 4x4
// Jacobi eigen-decomposition and checks cheirality, reprojection error and
// triangulation angle.

class Triangulator
{
public:

    explicit Triangulator(const TriangulationConfig& config = TriangulationConfig());

    Triangulator(const Triangulator&) = delete;
    Triangulator& operator=(const Triangulator&) = delete;

    ~Triangulator();

    bool initialize();

    bool isReady() const { return ready; }

    // trackRanges holds (first observation, observation count) per track.
    bool triangulate(const std::vector<SparseCamera>& cameras,
        const std::vector<uint32_t>& trackRanges,
        const std::vector<GpuObservation>& observations,
        std::vector<GpuTrackResult>& results);


    // Binary format:
    //   [magic "SPRS", version, cameraCount, pointCount] (uint32)
    //   cameraCount x (nameLength uint32, name, registered uint32,
    //                  fx fy cx cy, R[9], t[3] float)
    //   pointCount x (x y z float, r g b pad uint8, meanError float,
    //                 observationCount uint32, observationCount x (camera, feature uint32))
    static bool save(const std::string& path, const SparseModel& model);

    // ASCII PLY point clouds for MeshLab / CloudCompare.
    static bool savePointsPly(const std::string& path, const SparseModel& model);
    static bool saveCamerasPly(const std::string& path, const SparseModel& model);


private:

    void releaseResources();

    GLuint makeStorageBuffer(size_t bytes);

    TriangulationConfig config;

    bool ready = false;

    std::unique_ptr<ComputeShader> shader;

    GLint trackCountLocation = -1;
    GLint maxErrorLocation = -1;
    GLint minAngleLocation = -1;

    GLuint cameraBuffer = 0;
    GLuint trackBuffer = 0;
    GLuint observationBuffer = 0;
    GLuint resultBuffer = 0;
};


// Triangulation mode entry point: reads every *_pose.bin, chains the pairwise
// poses into one coordinate frame, builds feature tracks, triangulates them
// and writes Resources/Triangulation/{sparse.bin, points.ply, cameras.ply}.
// Samples each point's colour from the full-size photo of its first observation.
void colorizeSparseModel(SparseModel& model, const std::vector<SuperPointFeatures>& features);

bool runTriangulationMode();
