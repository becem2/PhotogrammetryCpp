#pragma once

#include <glad.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ComputeShader.h"
#include "Exif.h"
#include "Geometry.h"
#include "SuperPoint.h"


//-----------Output---------//

struct ReconstructedPoint
{
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    uint32_t index0 = 0;
    uint32_t index1 = 0;
};

struct PoseResult
{
    std::string image0;
    std::string image1;

    // All matrices in the keypoint coordinate system (network resolution).
    // Stored row-major.
    float K0[9] = {};
    float K1[9] = {};
    float R[9] = {};       // rotation taking camera 0 into camera 1
    float t[3] = {};       // translation taking camera 0 into camera 1

    int totalMatches = 0;
    int cheiralityInliers = 0;

    std::vector<ReconstructedPoint> points;
};


//-----------PoseEstimator (OpenGL compute pipeline)---------//
//
// Stage 2: turns a verified fundamental matrix into relative camera pose.
// E = K1^T F K0, 4 SVD pose candidates, cheirality selection and midpoint
// triangulation all run in compute shaders.

class PoseEstimator
{
public:

    explicit PoseEstimator(const std::string& shaderDirectory = "Resources/Shaders/");

    PoseEstimator(const PoseEstimator&) = delete;
    PoseEstimator& operator=(const PoseEstimator&) = delete;

    ~PoseEstimator();

    bool initialize();

    bool isReady() const { return ready; }

    bool estimate(const GeometryResult& geometry,
        const SuperPointFeatures& features0,
        const SuperPointFeatures& features1,
        const Intrinsics& intrinsics0,
        const Intrinsics& intrinsics1,
        PoseResult& result);


    // Reads the *_fundamental.bin files written by Geometry::save.
    static bool loadGeometry(const std::string& path, GeometryResult& result);

    // Binary format:
    //   [magic "POSE", version, name0Length, name1Length, totalMatches,
    //    cheiralityInliers] (uint32)
    //   K0[9], K1[9], R[9], t[3] (float, row-major)
    //   cheiralityInliers x (x, y, z float, index0 uint32, index1 uint32)
    static bool save(const std::string& path, const PoseResult& result);

    // Reads a file written by save.
    static bool load(const std::string& path, PoseResult& result);


private:

    bool createShaders();
    bool queryUniforms();
    bool createBuffers();
    void releaseResources();

    GLuint makeStorageBuffer(size_t bytes);

    std::string shaderDirectory;
    bool ready = false;

    std::unique_ptr<ComputeShader> essentialShader;
    std::unique_ptr<ComputeShader> cheiralityShader;
    std::unique_ptr<ComputeShader> selectShader;

    GLint cheiralityCount = -1;
    GLint selectCount = -1;

    GLuint fBuffer = 0;
    GLuint kBuffer = 0;
    GLuint candidateBuffer = 0;
    GLuint scoreBuffer = 0;
    GLuint points0Buffer = 0;
    GLuint points1Buffer = 0;
    GLuint indexBuffer = 0;
    GLuint finalRBuffer = 0;
    GLuint finalTBuffer = 0;
    GLuint points3DBuffer = 0;
    GLuint outputIndicesBuffer = 0;
    GLuint outputCountBuffer = 0;
};


// Pose mode entry point: reads all *_fundamental.bin files and writes one
// *_pose.bin per pair into Resources/Pose. The focal length comes from
// --focal35, else EXIF, else it is estimated from the matches (video frames,
// screenshots, PNGs). estimatedRatio > 0 replaces that estimate (used by the
// sparse reconstruction once it has refined it).
bool runPoseMode(double estimatedRatio = 0.0);

// The estimated focal length / photo diagonal, if the last pose run had to
// estimate it for every photo.
bool loadEstimatedFocal(double& focalRatio);
