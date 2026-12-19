#pragma once

#include <glad.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ComputeShader.h"
#include "SuperPoint.h"
#include "SuperGlue.h"


//-----------Configuration---------//

struct GeometryConfig
{
    // Number of RANSAC hypotheses per image pair.
    int ransacIterations = 256;

    // Sampson distance threshold in pixels (squared internally).
    float sampsonThreshold = 2.0f;

    // A model with fewer inliers than this is rejected.
    int minInliers = 8;

    uint32_t seed = 12345u;

    std::string shaderDirectory = "Resources/Shaders/";

    bool verbose = true;
};


//-----------Output---------//

struct GeometryResult
{
    std::string image0;
    std::string image1;

    // Row-major 3x3 fundamental matrix in keypoint coordinates (network
    // resolution, NOT the original photo size): x1^T F x0 = 0.
    float F[9] = {};

    int totalMatches = 0;
    int inlierCount = 0;

    // The subset of SuperGlue matches accepted by the refined model.
    std::vector<Match> inliers;
};


//-----------Geometry (OpenGL compute pipeline)---------//
//
// Stage 1 of the 3D pipeline: two-view geometric verification.
//
// Reads SuperPoint features and SuperGlue matches from disk, estimates a
// fundamental matrix with RANSAC entirely on the GPU, and writes the inliers.
//
// Every OpenGL method (initialize, estimateFundamental, destructor) must be
// called while the OpenGL context is current.

class Geometry
{
public:

    explicit Geometry(const GeometryConfig& config = GeometryConfig());

    Geometry(const Geometry&) = delete;
    Geometry& operator=(const Geometry&) = delete;

    ~Geometry();

    bool initialize();

    bool isReady() const { return ready; }

    const GeometryConfig& getConfig() const { return config; }

    // estimateFundamental always runs on the GPU. It returns false only on
    // I/O or OpenGL failure; a failed geometric fit is reported by
    // result.inlierCount < config.minInliers.
    bool estimateFundamental(const SuperPointFeatures& features0,
        const SuperPointFeatures& features1,
        const SuperGlueMatches& matches,
        GeometryResult& result);


    //-----------Binary file helpers---------//

    // Feature format written by SuperPoint::save:
    //   [magic "SPPT", version, count, dim] (uint32)
    //   count x (x, y, score float), count * dim descriptor floats
    static bool loadFeatures(const std::string& path, SuperPointFeatures& features);

    // Match format written by SuperGlue::save:
    //   [magic "SGMT", version, count0, count1, matchCount] (uint32)
    //   matchCount x (index0 uint32, index1 uint32, score float)
    static bool loadMatches(const std::string& path, SuperGlueMatches& matches);

    // Result format:
    //   [magic "GEOM", version, image0Length, image1Length, totalMatches,
    //    inlierCount] (uint32), then 9 float F (row-major),
    //   then the image0 and image1 names (no terminator),
    //   then inlierCount x (index0 uint32, index1 uint32, score float)
    static bool save(const std::string& path, const GeometryResult& result);


private:

    struct Uniforms
    {
        GLint normalizeMatchCount = -1;

        GLint hypothesisMatchCount = -1;
        GLint hypothesisCount = -1;
        GLint hypothesisSeed = -1;

        GLint scoreMatchCount = -1;
        GLint scoreThreshold2 = -1;

        GLint refitMatchCount = -1;
        GLint refitHypothesisCount = -1;
        GLint refitThreshold2 = -1;
    };

    bool createShaders();
    bool queryUniforms();
    bool createBuffers();
    void releaseResources();

    GLuint makeStorageBuffer(size_t bytes);


    GeometryConfig config;

    bool ready = false;

    std::unique_ptr<ComputeShader> normalizeShader;
    std::unique_ptr<ComputeShader> hypothesisShader;
    std::unique_ptr<ComputeShader> scoreShader;
    std::unique_ptr<ComputeShader> refitShader;

    Uniforms uniforms;

    GLuint points0Buffer = 0;
    GLuint points1Buffer = 0;
    GLuint matchBuffer = 0;
    GLuint normBuffer = 0;
    GLuint fBuffer = 0;
    GLuint scoreBuffer = 0;
    GLuint finalFBuffer = 0;
    GLuint finalCountBuffer = 0;
    GLuint maskBuffer = 0;
};


// Geometry mode entry point: reads all *_superglue.bin files, verifies them
// and writes one *_fundamental.bin per pair into Resources/Geometry.
bool runGeometryMode();
