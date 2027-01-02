#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "Geometry.h"
#include "Gpu.h"

#include "Function.h"
#include "Settings.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>


namespace
{
    constexpr uint32_t kFeatureMagic = 0x53505054;   // "SPPT"
    constexpr uint32_t kMatchMagic   = 0x53474D54;   // "SGMT"
    constexpr uint32_t kGeometryMagic = 0x47454F4D;  // "GEOM"
    constexpr uint32_t kVersion = 1;
}


Geometry::Geometry(const GeometryConfig& config)
    : config(config)
{
}


Geometry::~Geometry()
{
    releaseResources();
}


void Geometry::releaseResources()
{
    const GLuint buffers[] = {
        points0Buffer, points1Buffer, matchBuffer, normBuffer, fBuffer,
        scoreBuffer, finalFBuffer, finalCountBuffer, maskBuffer
    };

    for (GLuint buffer : buffers) {
        if (buffer != 0) glDeleteBuffers(1, &buffer);
    }

    points0Buffer = 0;
    points1Buffer = 0;
    matchBuffer = 0;
    normBuffer = 0;
    fBuffer = 0;
    scoreBuffer = 0;
    finalFBuffer = 0;
    finalCountBuffer = 0;
    maskBuffer = 0;

    normalizeShader.reset();
    hypothesisShader.reset();
    scoreShader.reset();
    refitShader.reset();

    ready = false;
}


GLuint Geometry::makeStorageBuffer(size_t bytes)
{
    GLuint buffer = 0;
    glGenBuffers(1, &buffer);

    if (buffer == 0) return 0;

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER, static_cast<GLsizeiptr>(bytes), nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

    return buffer;
}


bool Geometry::createShaders()
{
    const std::string directory = config.shaderDirectory;

    normalizeShader  = std::make_unique<ComputeShader>(directory + "GE_Normalize.comp.txt");
    hypothesisShader = std::make_unique<ComputeShader>(directory + "GE_Hypothesis.comp.txt");
    scoreShader      = std::make_unique<ComputeShader>(directory + "GE_Score.comp.txt");
    refitShader      = std::make_unique<ComputeShader>(directory + "GE_Refit.comp.txt");

    return normalizeShader->getProgram() != 0
        && hypothesisShader->getProgram() != 0
        && scoreShader->getProgram() != 0
        && refitShader->getProgram() != 0;
}


bool Geometry::queryUniforms()
{
    const GLuint normalize = normalizeShader->getProgram();
    const GLuint hypothesis = hypothesisShader->getProgram();
    const GLuint score = scoreShader->getProgram();
    const GLuint refit = refitShader->getProgram();

    uniforms.normalizeMatchCount = glGetUniformLocation(normalize, "uMatchCount");

    uniforms.hypothesisMatchCount = glGetUniformLocation(hypothesis, "uMatchCount");
    uniforms.hypothesisCount      = glGetUniformLocation(hypothesis, "uHypothesisCount");
    uniforms.hypothesisSeed       = glGetUniformLocation(hypothesis, "uSeed");

    uniforms.scoreMatchCount = glGetUniformLocation(score, "uMatchCount");
    uniforms.scoreThreshold2 = glGetUniformLocation(score, "uThreshold2");

    uniforms.refitMatchCount      = glGetUniformLocation(refit, "uMatchCount");
    uniforms.refitHypothesisCount = glGetUniformLocation(refit, "uHypothesisCount");
    uniforms.refitThreshold2      = glGetUniformLocation(refit, "uThreshold2");

    return true;
}


bool Geometry::createBuffers()
{
    const int iterations = std::max(1, config.ransacIterations);

    points0Buffer    = makeStorageBuffer(64);
    points1Buffer    = makeStorageBuffer(64);
    matchBuffer      = makeStorageBuffer(64);
    normBuffer       = makeStorageBuffer(2 * sizeof(float) * 4);
    fBuffer          = makeStorageBuffer(static_cast<size_t>(iterations) * 9 * sizeof(float));
    scoreBuffer      = makeStorageBuffer(static_cast<size_t>(iterations) * sizeof(int));
    finalFBuffer     = makeStorageBuffer(9 * sizeof(float));
    finalCountBuffer = makeStorageBuffer(sizeof(int));
    maskBuffer       = makeStorageBuffer(64);

    return points0Buffer != 0 && points1Buffer != 0 && matchBuffer != 0 && normBuffer != 0
        && fBuffer != 0 && scoreBuffer != 0 && finalFBuffer != 0
        && finalCountBuffer != 0 && maskBuffer != 0;
}


bool Geometry::initialize()
{
    releaseResources();

    if (!createShaders()) {
        std::cerr << "Geometry: failed to compile the compute shaders." << std::endl;
        return false;
    }

    queryUniforms();

    if (!createBuffers()) {
        std::cerr << "Geometry: failed to allocate GPU buffers." << std::endl;
        return false;
    }

    if (config.verbose) {
        std::cout << "Geometry: " << config.ransacIterations
            << " RANSAC hypotheses, Sampson threshold " << config.sampsonThreshold << " px" << std::endl;
    }

    ready = true;
    return true;
}


bool Geometry::estimateFundamental(const SuperPointFeatures& features0,
    const SuperPointFeatures& features1,
    const SuperGlueMatches& matches,
    GeometryResult& result)
{
    if (!ready) return false;

    // ---- collect valid correspondences (indices are into the full feature arrays) ----
    std::vector<float> points0;
    std::vector<float> points1;
    std::vector<uint32_t> pairs;
    std::vector<Match> validMatches;

    points0.reserve(matches.pairs.size() * 2);
    points1.reserve(matches.pairs.size() * 2);
    pairs.reserve(matches.pairs.size() * 2);
    validMatches.reserve(matches.pairs.size());

    for (const Match& pair : matches.pairs) {
        if (pair.index0 < 0 || pair.index1 < 0) continue;
        if (static_cast<size_t>(pair.index0) >= features0.count()) continue;
        if (static_cast<size_t>(pair.index1) >= features1.count()) continue;

        const Keypoint& kp0 = features0.keypoints[pair.index0];
        const Keypoint& kp1 = features1.keypoints[pair.index1];

        // The point buffers are compacted (one vec2 per valid match), so the
        // GPU index buffer must use the compact slot, NOT the original feature
        // index. Original indices are retained in validMatches for file output.
        const uint32_t slot = static_cast<uint32_t>(validMatches.size());

        points0.push_back(kp0.x);
        points0.push_back(kp0.y);
        points1.push_back(kp1.x);
        points1.push_back(kp1.y);
        pairs.push_back(slot);
        pairs.push_back(slot);
        validMatches.push_back(pair);
    }

    const int matchCount = static_cast<int>(validMatches.size());
    result.totalMatches = matchCount;
    result.inlierCount = 0;
    result.inliers.clear();
    for (int i = 0; i < 9; i++) result.F[i] = 0.0f;

    if (matchCount < 8) {
        std::cerr << "Geometry: fewer than 8 valid correspondences." << std::endl;
        return false;
    }

    const int iterations = std::max(1, config.ransacIterations);
    const float threshold2 = config.sampsonThreshold * config.sampsonThreshold;

    // ---- upload ----
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, points0Buffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER,
        static_cast<GLsizeiptr>(points0.size() * sizeof(float)), points0.data(), GL_DYNAMIC_DRAW);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, points1Buffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER,
        static_cast<GLsizeiptr>(points1.size() * sizeof(float)), points1.data(), GL_DYNAMIC_DRAW);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, matchBuffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER,
        static_cast<GLsizeiptr>(pairs.size() * sizeof(uint32_t)), pairs.data(), GL_DYNAMIC_DRAW);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, maskBuffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER,
        static_cast<GLsizeiptr>(matchCount * sizeof(uint32_t)), nullptr, GL_DYNAMIC_DRAW);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, points0Buffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, points1Buffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, matchBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, normBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, fBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, scoreBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, finalFBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, finalCountBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 8, maskBuffer);

    // ---- 1. Hartley normalization ----
    normalizeShader->use();
    glUniform1i(uniforms.normalizeMatchCount, matchCount);
    Gpu::dispatch(2, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // ---- 2. RANSAC hypotheses ----
    hypothesisShader->use();
    glUniform1i(uniforms.hypothesisMatchCount, matchCount);
    glUniform1i(uniforms.hypothesisCount, iterations);
    glUniform1ui(uniforms.hypothesisSeed, config.seed);
    Gpu::dispatch(static_cast<GLuint>((iterations + 63) / 64), 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // ---- 3. Inlier scoring ----
    scoreShader->use();
    glUniform1i(uniforms.scoreMatchCount, matchCount);
    glUniform1f(uniforms.scoreThreshold2, threshold2);
    Gpu::dispatch(static_cast<GLuint>(iterations), 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // ---- 4. Best model + refit + final mask ----
    refitShader->use();
    glUniform1i(uniforms.refitMatchCount, matchCount);
    glUniform1i(uniforms.refitHypothesisCount, iterations);
    glUniform1f(uniforms.refitThreshold2, threshold2);
    Gpu::dispatch(1, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // ---- read back ----
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, finalFBuffer);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 9 * sizeof(float), result.F);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, finalCountBuffer);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(int), &result.inlierCount);

    std::vector<uint32_t> mask(static_cast<size_t>(matchCount));
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, maskBuffer);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0,
        static_cast<GLsizeiptr>(mask.size() * sizeof(uint32_t)), mask.data());

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

    result.inliers.reserve(static_cast<size_t>(std::max(0, result.inlierCount)));
    for (int i = 0; i < matchCount; i++) {
        if (mask[i] != 0) result.inliers.push_back(validMatches[i]);
    }

    if (config.verbose) {
        const float ratio = 100.0f * static_cast<float>(result.inlierCount) /
            static_cast<float>(std::max(1, matchCount));
        std::cout << "Geometry: " << result.inlierCount << " / " << matchCount
            << " inliers (" << ratio << "%)" << std::endl;
    }

    return true;
}


//-----------Binary I/O---------//

bool Geometry::loadFeatures(const std::string& path, SuperPointFeatures& features)
{
    std::ifstream file(path, std::ios::binary);

    if (!file.is_open()) {
        std::cerr << "Geometry: could not open feature file '" << path << "'" << std::endl;
        return false;
    }

    uint32_t magic = 0, version = 0, count = 0, dimension = 0;

    file.read(reinterpret_cast<char*>(&magic), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&version), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&count), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&dimension), sizeof(uint32_t));

    if (!file || magic != kFeatureMagic || version != kVersion ||
        dimension != SuperPointFeatures::DescriptorDimension) {
        std::cerr << "Geometry: invalid feature file '" << path << "'" << std::endl;
        return false;
    }

    features.keypoints.resize(count);

    for (uint32_t i = 0; i < count; i++) {
        Keypoint& kp = features.keypoints[i];
        file.read(reinterpret_cast<char*>(&kp.x), sizeof(float));
        file.read(reinterpret_cast<char*>(&kp.y), sizeof(float));
        file.read(reinterpret_cast<char*>(&kp.score), sizeof(float));
    }

    features.descriptors.resize(static_cast<size_t>(count) * dimension);
    file.read(reinterpret_cast<char*>(features.descriptors.data()),
        static_cast<std::streamsize>(features.descriptors.size() * sizeof(float)));

    if (!file) {
        std::cerr << "Geometry: truncated feature file '" << path << "'" << std::endl;
        return false;
    }

    return true;
}


bool Geometry::loadMatches(const std::string& path, SuperGlueMatches& matches)
{
    std::ifstream file(path, std::ios::binary);

    if (!file.is_open()) {
        std::cerr << "Geometry: could not open match file '" << path << "'" << std::endl;
        return false;
    }

    uint32_t magic = 0, version = 0, count0 = 0, count1 = 0, matchCount = 0;

    file.read(reinterpret_cast<char*>(&magic), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&version), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&count0), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&count1), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&matchCount), sizeof(uint32_t));

    if (!file || magic != kMatchMagic || version != kVersion) {
        std::cerr << "Geometry: invalid match file '" << path << "'" << std::endl;
        return false;
    }

    matches.keypointCount0 = static_cast<int>(count0);
    matches.keypointCount1 = static_cast<int>(count1);
    matches.pairs.resize(matchCount);

    for (uint32_t i = 0; i < matchCount; i++) {
        uint32_t index0 = 0, index1 = 0;
        float score = 0.0f;

        file.read(reinterpret_cast<char*>(&index0), sizeof(uint32_t));
        file.read(reinterpret_cast<char*>(&index1), sizeof(uint32_t));
        file.read(reinterpret_cast<char*>(&score), sizeof(float));

        matches.pairs[i].index0 = static_cast<int>(index0);
        matches.pairs[i].index1 = static_cast<int>(index1);
        matches.pairs[i].score = score;
    }

    if (!file) {
        std::cerr << "Geometry: truncated match file '" << path << "'" << std::endl;
        return false;
    }

    return true;
}


bool Geometry::save(const std::string& path, const GeometryResult& result)
{
    std::ofstream file(path, std::ios::binary);

    if (!file.is_open()) {
        std::cerr << "Geometry: could not create result file '" << path << "'" << std::endl;
        return false;
    }

    const uint32_t name0Length = static_cast<uint32_t>(result.image0.size());
    const uint32_t name1Length = static_cast<uint32_t>(result.image1.size());
    const uint32_t totalMatches = static_cast<uint32_t>(result.totalMatches);
    const uint32_t inlierCount = static_cast<uint32_t>(result.inliers.size());

    file.write(reinterpret_cast<const char*>(&kGeometryMagic), sizeof(uint32_t));
    file.write(reinterpret_cast<const char*>(&kVersion), sizeof(uint32_t));
    file.write(reinterpret_cast<const char*>(&name0Length), sizeof(uint32_t));
    file.write(reinterpret_cast<const char*>(&name1Length), sizeof(uint32_t));
    file.write(reinterpret_cast<const char*>(&totalMatches), sizeof(uint32_t));
    file.write(reinterpret_cast<const char*>(&inlierCount), sizeof(uint32_t));

    for (float value : result.F) {
        file.write(reinterpret_cast<const char*>(&value), sizeof(float));
    }

    file.write(result.image0.data(), static_cast<std::streamsize>(result.image0.size()));
    file.write(result.image1.data(), static_cast<std::streamsize>(result.image1.size()));

    for (const Match& pair : result.inliers) {
        const uint32_t index0 = static_cast<uint32_t>(pair.index0);
        const uint32_t index1 = static_cast<uint32_t>(pair.index1);

        file.write(reinterpret_cast<const char*>(&index0), sizeof(uint32_t));
        file.write(reinterpret_cast<const char*>(&index1), sizeof(uint32_t));
        file.write(reinterpret_cast<const char*>(&pair.score), sizeof(float));
    }

    file.close();
    return static_cast<bool>(file);
}


//-----------Mode---------//

bool runGeometryMode()
{
    std::cout << "\n=============== Geometry Verification Mode ===============" << std::endl;

    if (!Function::createDirectory(Settings::geometryFolder)) {
        return false;
    }

    if (!std::filesystem::exists(Settings::featureFolder) ||
        !std::filesystem::exists(Settings::matchFolder)) {
        std::cout << "ERROR: run Feature Detection first (missing feature or match folder)." << std::endl;
        return false;
    }

    GeometryConfig config;

    Geometry geometry(config);

    if (!geometry.initialize()) {
        std::cout << "ERROR: Geometry failed to initialize!" << std::endl;
        return false;
    }

    // Match files are named <imageA>_<imageB>_superglue.bin. Feature files are
    // <name>_superpoint.bin. Find the two feature stems that compose each base name,
    // preferring the longest match so names containing underscores still work.
    std::vector<std::string> featureStems;

    for (const auto& entry : std::filesystem::directory_iterator(Settings::featureFolder)) {
        if (!entry.is_regular_file()) continue;

        const std::string name = entry.path().stem().string();
        constexpr const char* suffix = "_superpoint";

        if (name.size() > std::strlen(suffix) &&
            name.compare(name.size() - std::strlen(suffix), std::strlen(suffix), suffix) == 0) {
            featureStems.push_back(name.substr(0, name.size() - std::strlen(suffix)));
        }
    }

    std::sort(featureStems.begin(), featureStems.end(),
        [](const std::string& a, const std::string& b) { return a.size() > b.size(); });

    int processed = 0;
    int accepted = 0;

    for (const auto& entry : std::filesystem::directory_iterator(Settings::matchFolder)) {
        if (!entry.is_regular_file()) continue;

        const std::string fileName = entry.path().filename().string();
        constexpr const char* suffix = "_superglue.bin";

        if (fileName.size() <= std::strlen(suffix) ||
            fileName.compare(fileName.size() - std::strlen(suffix), std::strlen(suffix), suffix) != 0) {
            continue;
        }

        const std::string base = fileName.substr(0, fileName.size() - std::strlen(suffix));

        std::string first;
        std::string second;

        for (const std::string& stem : featureStems) {
            const std::string prefix = stem + "_";

            if (base.compare(0, prefix.size(), prefix) != 0) continue;

            const std::string rest = base.substr(prefix.size());

            if (std::find(featureStems.begin(), featureStems.end(), rest) != featureStems.end()) {
                first = stem;
                second = rest;
                break;
            }
        }

        if (first.empty() || second.empty()) {
            std::cout << "Geometry: skipping '" << fileName << "' (feature files not found)." << std::endl;
            continue;
        }

        std::cout << "\nGeometry: '" << first << "' <-> '" << second << "'" << std::endl;

        SuperPointFeatures features0;
        SuperPointFeatures features1;
        SuperGlueMatches matches;

        const std::string path0 = (std::filesystem::path(Settings::featureFolder) / (first + "_superpoint.bin")).string();
        const std::string path1 = (std::filesystem::path(Settings::featureFolder) / (second + "_superpoint.bin")).string();

        if (!Geometry::loadFeatures(path0, features0) ||
            !Geometry::loadFeatures(path1, features1) ||
            !Geometry::loadMatches(entry.path().string(), matches)) {
            continue;
        }

        processed++;

        GeometryResult result;

        if (!geometry.estimateFundamental(features0, features1, matches, result)) {
            continue;
        }

        if (result.inlierCount < config.minInliers) {
            std::cout << "Geometry: rejected '" << base
                << "' (only " << result.inlierCount << " inliers)." << std::endl;
            continue;
        }

        result.image0 = first;
        result.image1 = second;

        const std::string outputName = base + "_fundamental.bin";
        const std::string outputPath = (std::filesystem::path(Settings::geometryFolder) / outputName).string();

        if (Geometry::save(outputPath, result)) {
            std::cout << "Geometry file saved: " << outputPath << std::endl;
            accepted++;
        } else {
            std::cout << "ERROR: Failed while writing geometry file!" << std::endl;
        }
    }

    std::cout << "\nGeometry summary: " << accepted << " / " << processed
        << " pairs accepted" << std::endl;
    std::cout << "=============================================" << std::endl;

    return accepted > 0;
}
