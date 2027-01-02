#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "Triangulation.h"
#include "Gpu.h"

#include "Function.h"
#include "Geometry.h"
#include "PoseEstimation.h"
#include "Settings.h"
#include "stb_image.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <queue>
#include <unordered_map>


namespace
{
    constexpr uint32_t kSparseMagic = 0x53505253;   // "SPRS"
    constexpr uint32_t kVersion = 1;


    //-----------Small row-major 3x3 helpers---------//

    void multiply3(const float a[9], const float b[9], float result[9])
    {
        float out[9];
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                out[r * 3 + c] = a[r * 3 + 0] * b[0 * 3 + c]
                               + a[r * 3 + 1] * b[1 * 3 + c]
                               + a[r * 3 + 2] * b[2 * 3 + c];
            }
        }
        std::memcpy(result, out, sizeof(out));
    }

    void multiply3v(const float m[9], const float v[3], float result[3])
    {
        float out[3];
        for (int r = 0; r < 3; r++) {
            out[r] = m[r * 3 + 0] * v[0] + m[r * 3 + 1] * v[1] + m[r * 3 + 2] * v[2];
        }
        std::memcpy(result, out, sizeof(out));
    }

    void transpose3(const float m[9], float result[9])
    {
        float out[9];
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) out[r * 3 + c] = m[c * 3 + r];
        }
        std::memcpy(result, out, sizeof(out));
    }

    // Camera centre in world coordinates: C = -R^T t
    void cameraCentre(const SparseCamera& camera, float centre[3])
    {
        float Rt[9];
        transpose3(camera.R, Rt);
        multiply3v(Rt, camera.t, centre);
        for (int i = 0; i < 3; i++) centre[i] = -centre[i];
    }


    //-----------Pairwise pose as a graph edge---------//

    struct PoseEdge
    {
        int camera0 = -1;
        int camera1 = -1;

        PoseResult pose;

        // Depth (z) of every reconstructed point in each of the two cameras,
        // at the unit scale of this pair (|t| = 1), keyed by feature index.
        std::unordered_map<uint32_t, float> depth0;
        std::unordered_map<uint32_t, float> depth1;
    };


    //-----------Union-find for the feature tracks---------//

    struct UnionFind
    {
        std::vector<int> parent;

        int add()
        {
            parent.push_back(static_cast<int>(parent.size()));
            return parent.back();
        }

        int find(int x)
        {
            while (parent[x] != x) {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            return x;
        }

        void unite(int a, int b)
        {
            a = find(a);
            b = find(b);
            if (a != b) parent[std::max(a, b)] = std::min(a, b);
        }
    };


    std::string lowerCase(std::string value)
    {
        std::transform(value.begin(), value.end(), value.begin(),
            [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return value;
    }

    std::string findImagePath(const std::string& name)
    {
        std::string fallback;

        for (const auto& entry : std::filesystem::directory_iterator(Settings::imageFolder)) {
            if (!entry.is_regular_file()) continue;

            const std::string stem = entry.path().stem().string();

            if (stem == name) return entry.path().string();
            if (fallback.empty() && lowerCase(stem) == lowerCase(name)) fallback = entry.path().string();
        }

        return fallback;
    }

    float median(std::vector<float> values)
    {
        const size_t middle = values.size() / 2;
        std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(middle), values.end());
        return values[middle];
    }
}


//-----------Triangulator---------//

Triangulator::Triangulator(const TriangulationConfig& config)
    : config(config)
{
}


Triangulator::~Triangulator()
{
    releaseResources();
}


void Triangulator::releaseResources()
{
    const GLuint buffers[] = { cameraBuffer, trackBuffer, observationBuffer, resultBuffer };

    for (GLuint buffer : buffers) {
        if (buffer != 0) glDeleteBuffers(1, &buffer);
    }

    cameraBuffer = 0;
    trackBuffer = 0;
    observationBuffer = 0;
    resultBuffer = 0;

    shader.reset();
    ready = false;
}


GLuint Triangulator::makeStorageBuffer(size_t bytes)
{
    GLuint buffer = 0;
    glGenBuffers(1, &buffer);

    if (buffer == 0) return 0;

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER, static_cast<GLsizeiptr>(bytes), nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

    return buffer;
}


bool Triangulator::initialize()
{
    releaseResources();

    shader = std::make_unique<ComputeShader>(config.shaderDirectory + "GE_Triangulate.comp.txt");

    if (shader->getProgram() == 0) {
        std::cerr << "Triangulator: failed to compile the compute shader." << std::endl;
        return false;
    }

    trackCountLocation = glGetUniformLocation(shader->getProgram(), "uTrackCount");
    maxErrorLocation = glGetUniformLocation(shader->getProgram(), "uMaxError");
    minAngleLocation = glGetUniformLocation(shader->getProgram(), "uMinAngle");

    cameraBuffer = makeStorageBuffer(64);
    trackBuffer = makeStorageBuffer(64);
    observationBuffer = makeStorageBuffer(64);
    resultBuffer = makeStorageBuffer(64);

    if (cameraBuffer == 0 || trackBuffer == 0 || observationBuffer == 0 || resultBuffer == 0) {
        std::cerr << "Triangulator: failed to allocate GPU buffers." << std::endl;
        return false;
    }

    if (config.verbose) {
        std::cout << "Triangulator: max reprojection error " << config.maxReprojectionError
            << " px, min triangulation angle " << config.minTriangulationAngle << " deg" << std::endl;
    }

    ready = true;
    return true;
}


bool Triangulator::triangulate(const std::vector<SparseCamera>& cameras,
    const std::vector<uint32_t>& trackRanges,
    const std::vector<GpuObservation>& observations,
    std::vector<GpuTrackResult>& results)
{
    if (!ready) return false;

    const size_t trackCount = trackRanges.size() / 2;
    results.assign(trackCount, GpuTrackResult{});

    if (trackCount == 0 || observations.empty() || cameras.empty()) return true;

    // ---- cameras: fx, fy, cx, cy, R[9], t[3] ----
    std::vector<float> cameraData;
    cameraData.reserve(cameras.size() * 16);

    for (const SparseCamera& camera : cameras) {
        cameraData.push_back(camera.fx);
        cameraData.push_back(camera.fy);
        cameraData.push_back(camera.cx);
        cameraData.push_back(camera.cy);
        cameraData.insert(cameraData.end(), camera.R, camera.R + 9);
        cameraData.insert(cameraData.end(), camera.t, camera.t + 3);
    }

    // ---- upload ----
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, cameraBuffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER,
        static_cast<GLsizeiptr>(cameraData.size() * sizeof(float)), cameraData.data(), GL_DYNAMIC_DRAW);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, trackBuffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER,
        static_cast<GLsizeiptr>(trackRanges.size() * sizeof(uint32_t)), trackRanges.data(), GL_DYNAMIC_DRAW);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, observationBuffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER,
        static_cast<GLsizeiptr>(observations.size() * sizeof(GpuObservation)), observations.data(), GL_DYNAMIC_DRAW);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, resultBuffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER,
        static_cast<GLsizeiptr>(trackCount * sizeof(GpuTrackResult)), nullptr, GL_DYNAMIC_DRAW);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, cameraBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, trackBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, observationBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, resultBuffer);

    // ---- dispatch ----
    shader->use();
    glUniform1i(trackCountLocation, static_cast<GLint>(trackCount));
    glUniform1f(maxErrorLocation, config.maxReprojectionError);
    glUniform1f(minAngleLocation, config.minTriangulationAngle);
    Gpu::dispatch(static_cast<GLuint>((trackCount + 63) / 64), 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // ---- read back ----
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, resultBuffer);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0,
        static_cast<GLsizeiptr>(trackCount * sizeof(GpuTrackResult)), results.data());
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

    return true;
}


//-----------Output files---------//

bool Triangulator::save(const std::string& path, const SparseModel& model)
{
    std::ofstream file(path, std::ios::binary);

    if (!file.is_open()) {
        std::cerr << "Triangulator: could not create '" << path << "'" << std::endl;
        return false;
    }

    auto writeU32 = [&](uint32_t value) { file.write(reinterpret_cast<const char*>(&value), sizeof(uint32_t)); };
    auto writeF32 = [&](float value) { file.write(reinterpret_cast<const char*>(&value), sizeof(float)); };

    writeU32(kSparseMagic);
    writeU32(kVersion);
    writeU32(static_cast<uint32_t>(model.cameras.size()));
    writeU32(static_cast<uint32_t>(model.points.size()));

    for (const SparseCamera& camera : model.cameras) {
        writeU32(static_cast<uint32_t>(camera.name.size()));
        file.write(camera.name.data(), static_cast<std::streamsize>(camera.name.size()));
        writeU32(camera.registered ? 1u : 0u);
        writeF32(camera.fx);
        writeF32(camera.fy);
        writeF32(camera.cx);
        writeF32(camera.cy);
        for (float value : camera.R) writeF32(value);
        for (float value : camera.t) writeF32(value);
    }

    for (const SparsePoint& point : model.points) {
        writeF32(point.x);
        writeF32(point.y);
        writeF32(point.z);

        const uint8_t colour[4] = { point.r, point.g, point.b, 0 };
        file.write(reinterpret_cast<const char*>(colour), 4);

        writeF32(point.meanError);
        writeU32(static_cast<uint32_t>(point.observations.size()));

        for (const TrackObservation& observation : point.observations) {
            writeU32(observation.camera);
            writeU32(observation.feature);
        }
    }

    file.close();
    return static_cast<bool>(file);
}


bool Triangulator::savePointsPly(const std::string& path, const SparseModel& model)
{
    std::ofstream file(path);

    if (!file.is_open()) {
        std::cerr << "Triangulator: could not create '" << path << "'" << std::endl;
        return false;
    }

    file << "ply\nformat ascii 1.0\n"
        << "element vertex " << model.points.size() << "\n"
        << "property float x\nproperty float y\nproperty float z\n"
        << "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        << "end_header\n";

    file << std::setprecision(7);

    for (const SparsePoint& point : model.points) {
        file << point.x << ' ' << point.y << ' ' << point.z << ' '
            << static_cast<int>(point.r) << ' ' << static_cast<int>(point.g) << ' '
            << static_cast<int>(point.b) << '\n';
    }

    file.close();
    return static_cast<bool>(file);
}


bool Triangulator::saveCamerasPly(const std::string& path, const SparseModel& model)
{
    std::ofstream file(path);

    if (!file.is_open()) {
        std::cerr << "Triangulator: could not create '" << path << "'" << std::endl;
        return false;
    }

    size_t registered = 0;
    for (const SparseCamera& camera : model.cameras) {
        if (camera.registered) registered++;
    }

    file << "ply\nformat ascii 1.0\n"
        << "comment camera centres, red = first registered camera\n"
        << "element vertex " << registered << "\n"
        << "property float x\nproperty float y\nproperty float z\n"
        << "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        << "end_header\n";

    file << std::setprecision(7);

    bool first = true;
    for (const SparseCamera& camera : model.cameras) {
        if (!camera.registered) continue;

        float centre[3];
        cameraCentre(camera, centre);

        file << centre[0] << ' ' << centre[1] << ' ' << centre[2] << ' '
            << (first ? "255 0 0" : "0 160 255") << '\n';
        first = false;
    }

    file.close();
    return static_cast<bool>(file);
}


//-----------Mode---------//

namespace
{
    // Chains the pairwise poses into one world frame (the root camera's).
    // Every pairwise pose has its own unknown scale (|t| = 1). When a pose
    // u -> v is added, its scale is the median ratio between the depths that
    // the already registered poses give to features of camera u and the
    // depths this pose gives to the same features.
    int registerCameras(std::vector<SparseCamera>& cameras, const std::vector<PoseEdge>& edges,
        const TriangulationConfig& config)
    {
        const int cameraCount = static_cast<int>(cameras.size());

        std::vector<std::vector<int>> adjacency(static_cast<size_t>(cameraCount));
        for (int e = 0; e < static_cast<int>(edges.size()); e++) {
            adjacency[edges[e].camera0].push_back(e);
            adjacency[edges[e].camera1].push_back(e);
        }

        // ---- largest connected component; its first image is the root ----
        std::vector<int> component(static_cast<size_t>(cameraCount), -1);
        int bestRoot = -1;
        int bestSize = 0;

        for (int start = 0; start < cameraCount; start++) {
            if (component[start] != -1 || adjacency[start].empty()) continue;

            int size = 0;
            std::queue<int> pending;
            pending.push(start);
            component[start] = start;

            while (!pending.empty()) {
                const int u = pending.front();
                pending.pop();
                size++;

                for (int e : adjacency[u]) {
                    const int v = edges[e].camera0 == u ? edges[e].camera1 : edges[e].camera0;
                    if (component[v] == -1) {
                        component[v] = start;
                        pending.push(v);
                    }
                }
            }

            if (size > bestSize) {
                bestSize = size;
                bestRoot = start;
            }
        }

        if (bestRoot < 0) return 0;

        // ---- breadth-first registration with scale transfer ----
        std::vector<std::unordered_map<uint32_t, float>> worldDepth(static_cast<size_t>(cameraCount));

        SparseCamera& root = cameras[bestRoot];
        root.registered = true;

        int registered = 1;
        std::queue<int> pending;
        pending.push(bestRoot);

        while (!pending.empty()) {
            const int u = pending.front();
            pending.pop();

            for (int e : adjacency[u]) {
                const PoseEdge& edge = edges[e];
                const bool forward = edge.camera0 == u;
                const int v = forward ? edge.camera1 : edge.camera0;

                if (cameras[v].registered) continue;

                // Relative pose u -> v (X_v = Ruv X_u + tuv) and depths in u / v.
                float Ruv[9];
                float tuv[3];

                if (forward) {
                    std::memcpy(Ruv, edge.pose.R, sizeof(Ruv));
                    std::memcpy(tuv, edge.pose.t, sizeof(tuv));
                } else {
                    transpose3(edge.pose.R, Ruv);
                    multiply3v(Ruv, edge.pose.t, tuv);
                    for (float& value : tuv) value = -value;
                }

                const auto& depthU = forward ? edge.depth0 : edge.depth1;
                const auto& depthV = forward ? edge.depth1 : edge.depth0;

                // ---- scale of this pose in world units ----
                float scale = 1.0f;

                if (!worldDepth[u].empty()) {
                    std::vector<float> ratios;

                    for (const auto& [feature, depth] : depthU) {
                        const auto found = worldDepth[u].find(feature);
                        if (found == worldDepth[u].end()) continue;
                        if (depth > 0.0f && found->second > 0.0f) ratios.push_back(found->second / depth);
                    }

                    if (static_cast<int>(ratios.size()) < config.minScaleFeatures) {
                        std::cout << "Triangulation: '" << cameras[u].name << "' -> '" << cameras[v].name
                            << "' shares only " << ratios.size() << " features, scale unknown, edge skipped."
                            << std::endl;
                        continue;
                    }

                    scale = median(ratios);
                }

                // More depths in u for the next poses that start from u.
                for (const auto& [feature, depth] : depthU) worldDepth[u].emplace(feature, scale * depth);

                // ---- world pose of v: R_v = Ruv R_u, t_v = Ruv t_u + scale * tuv ----
                SparseCamera& from = cameras[u];
                SparseCamera& to = cameras[v];

                multiply3(Ruv, from.R, to.R);
                multiply3v(Ruv, from.t, to.t);
                for (int i = 0; i < 3; i++) to.t[i] += scale * tuv[i];

                to.registered = true;
                registered++;

                for (const auto& [feature, depth] : depthV) worldDepth[v].emplace(feature, scale * depth);

                if (config.verbose) {
                    std::cout << "Triangulation: registered '" << to.name << "' from '" << from.name
                        << "' (scale " << scale << ")" << std::endl;
                }

                pending.push(v);
            }
        }

        return registered;
    }


    // Samples every point's colour from the photo of its first observation.
    void colorizePoints(SparseModel& model, const std::vector<SuperPointFeatures>& features)
    {
        std::vector<std::vector<size_t>> pointsPerCamera(model.cameras.size());

        for (size_t p = 0; p < model.points.size(); p++) {
            pointsPerCamera[model.points[p].observations.front().camera].push_back(p);
        }

        for (size_t c = 0; c < model.cameras.size(); c++) {
            if (pointsPerCamera[c].empty()) continue;

            const std::string path = findImagePath(model.cameras[c].name);
            if (path.empty()) continue;

            int width = 0, height = 0, channels = 0;
            unsigned char* pixels = stbi_load(path.c_str(), &width, &height, &channels, 3);
            if (!pixels) continue;

            const ImageSize network = Function::computeNetworkSize({ width, height }, Settings::maxLongSide);
            const float scaleX = static_cast<float>(width) / static_cast<float>(network.width);
            const float scaleY = static_cast<float>(height) / static_cast<float>(network.height);

            for (size_t p : pointsPerCamera[c]) {
                SparsePoint& point = model.points[p];
                const Keypoint& kp = features[c].keypoints[point.observations.front().feature];

                // Network pixel centre -> source pixel
                const int x = std::clamp(static_cast<int>(std::lround((kp.x + 0.5f) * scaleX - 0.5f)), 0, width - 1);
                const int y = std::clamp(static_cast<int>(std::lround((kp.y + 0.5f) * scaleY - 0.5f)), 0, height - 1);

                const unsigned char* rgb = pixels + (static_cast<size_t>(y) * width + x) * 3;
                point.r = rgb[0];
                point.g = rgb[1];
                point.b = rgb[2];
            }

            stbi_image_free(pixels);
        }
    }
}


void colorizeSparseModel(SparseModel& model, const std::vector<SuperPointFeatures>& features)
{
    colorizePoints(model, features);
}


bool runTriangulationMode()
{
    namespace fs = std::filesystem;

    std::cout << "\n=============== Triangulation Mode ===============" << std::endl;

    if (!Function::createDirectory(Settings::triangulationFolder)) return false;

    if (!fs::exists(Settings::poseFolder)) {
        std::cout << "ERROR: run Camera Pose first (missing pose folder)." << std::endl;
        return false;
    }

    TriangulationConfig config;


    // ---------Load every pairwise pose---------
    std::vector<PoseEdge> edges;
    std::map<std::string, int> cameraIndex;     // sorted by image name

    for (const auto& entry : fs::directory_iterator(Settings::poseFolder)) {
        if (!entry.is_regular_file()) continue;

        const std::string fileName = entry.path().filename().string();
        constexpr const char* suffix = "_pose.bin";

        if (fileName.size() <= std::strlen(suffix) ||
            fileName.compare(fileName.size() - std::strlen(suffix), std::strlen(suffix), suffix) != 0) {
            continue;
        }

        PoseEdge edge;
        if (!PoseEstimator::load(entry.path().string(), edge.pose)) continue;
        if (edge.pose.points.empty()) continue;

        cameraIndex.emplace(edge.pose.image0, 0);
        cameraIndex.emplace(edge.pose.image1, 0);
        edges.push_back(std::move(edge));
    }

    if (edges.empty()) {
        std::cout << "ERROR: no pose files found in " << Settings::poseFolder << std::endl;
        return false;
    }

    SparseModel model;

    for (auto& [name, index] : cameraIndex) {
        index = static_cast<int>(model.cameras.size());
        SparseCamera camera;
        camera.name = name;
        model.cameras.push_back(camera);
    }

    for (PoseEdge& edge : edges) {
        edge.camera0 = cameraIndex[edge.pose.image0];
        edge.camera1 = cameraIndex[edge.pose.image1];

        SparseCamera& camera0 = model.cameras[edge.camera0];
        SparseCamera& camera1 = model.cameras[edge.camera1];

        if (camera0.fx == 0.0f) {
            camera0.fx = edge.pose.K0[0]; camera0.fy = edge.pose.K0[4];
            camera0.cx = edge.pose.K0[2]; camera0.cy = edge.pose.K0[5];
        }
        if (camera1.fx == 0.0f) {
            camera1.fx = edge.pose.K1[0]; camera1.fy = edge.pose.K1[4];
            camera1.cx = edge.pose.K1[2]; camera1.cy = edge.pose.K1[5];
        }

        for (const ReconstructedPoint& point : edge.pose.points) {
            const float X[3] = { point.x, point.y, point.z };
            float Xb[3];
            multiply3v(edge.pose.R, X, Xb);

            edge.depth0[point.index0] = point.z;
            edge.depth1[point.index1] = Xb[2] + edge.pose.t[2];
        }
    }

    std::cout << "Triangulation: " << edges.size() << " pairwise poses, "
        << model.cameras.size() << " images" << std::endl;


    // ---------Chain the poses into one frame---------
    const int registered = registerCameras(model.cameras, edges, config);

    std::cout << "Triangulation: " << registered << " / " << model.cameras.size()
        << " cameras registered" << std::endl;

    if (registered < 2) {
        std::cout << "ERROR: fewer than two cameras could be registered." << std::endl;
        return false;
    }


    // ---------Feature tracks---------
    UnionFind unionFind;
    std::unordered_map<uint64_t, int> nodeOf;
    std::vector<TrackObservation> nodes;

    auto node = [&](int camera, uint32_t feature) {
        const uint64_t key = (static_cast<uint64_t>(camera) << 32) | feature;
        const auto found = nodeOf.find(key);
        if (found != nodeOf.end()) return found->second;

        const int id = unionFind.add();
        nodeOf.emplace(key, id);
        nodes.push_back({ static_cast<uint32_t>(camera), feature });
        return id;
    };

    for (const PoseEdge& edge : edges) {
        if (!model.cameras[edge.camera0].registered || !model.cameras[edge.camera1].registered) continue;

        for (const ReconstructedPoint& point : edge.pose.points) {
            unionFind.unite(node(edge.camera0, point.index0), node(edge.camera1, point.index1));
        }
    }

    std::unordered_map<int, std::vector<TrackObservation>> groups;
    for (int id = 0; id < static_cast<int>(nodes.size()); id++) {
        groups[unionFind.find(id)].push_back(nodes[id]);
    }


    // ---------Keypoint positions---------
    std::vector<SuperPointFeatures> features(model.cameras.size());

    for (size_t c = 0; c < model.cameras.size(); c++) {
        if (!model.cameras[c].registered) continue;

        const std::string path =
            (fs::path(Settings::featureFolder) / (model.cameras[c].name + "_superpoint.bin")).string();

        if (!Geometry::loadFeatures(path, features[c])) {
            std::cout << "Triangulation: missing features for '" << model.cameras[c].name
                << "', its observations are dropped." << std::endl;
            model.cameras[c].registered = false;
        }
    }


    // ---------GPU input---------
    std::vector<std::vector<TrackObservation>> tracks;
    std::vector<uint32_t> trackRanges;
    std::vector<GpuObservation> observations;
    int conflicting = 0;

    for (auto& [root, group] : groups) {
        std::sort(group.begin(), group.end(), [](const TrackObservation& a, const TrackObservation& b) {
            return a.camera != b.camera ? a.camera < b.camera : a.feature < b.feature;
        });

        // Two different keypoints of one image in the same track: a wrong match somewhere.
        bool conflict = false;
        for (size_t i = 1; i < group.size(); i++) {
            if (group[i].camera == group[i - 1].camera) { conflict = true; break; }
        }
        if (conflict) { conflicting++; continue; }

        std::vector<TrackObservation> track;
        for (const TrackObservation& observation : group) {
            const SparseCamera& camera = model.cameras[observation.camera];
            if (!camera.registered) continue;
            if (observation.feature >= features[observation.camera].count()) continue;
            track.push_back(observation);
        }

        if (track.size() < 2) continue;

        trackRanges.push_back(static_cast<uint32_t>(observations.size()));
        trackRanges.push_back(static_cast<uint32_t>(track.size()));

        for (const TrackObservation& observation : track) {
            const Keypoint& kp = features[observation.camera].keypoints[observation.feature];

            GpuObservation gpu;
            gpu.x = kp.x;
            gpu.y = kp.y;
            gpu.camera = observation.camera;
            observations.push_back(gpu);
        }

        tracks.push_back(std::move(track));
    }

    std::cout << "Triangulation: " << tracks.size() << " tracks, " << observations.size()
        << " observations (" << conflicting << " inconsistent tracks dropped)" << std::endl;


    // ---------Triangulate on the GPU---------
    Triangulator triangulator(config);

    if (!triangulator.initialize()) {
        std::cout << "ERROR: Triangulator failed to initialize!" << std::endl;
        return false;
    }

    std::vector<GpuTrackResult> results;

    if (!triangulator.triangulate(model.cameras, trackRanges, observations, results)) {
        std::cout << "ERROR: triangulation failed!" << std::endl;
        return false;
    }

    double errorSum = 0.0;
    size_t lengthSum = 0;
    std::map<size_t, size_t> lengthHistogram;
    size_t rejected[5] = {};
    std::vector<float> angles;
    std::vector<float> errors;

    for (size_t i = 0; i < tracks.size(); i++) {
        const GpuTrackResult& result = results[i];

        const int reason = std::clamp(static_cast<int>(result.reason + 0.5f), 0, 4);
        rejected[reason]++;

        if (reason == 0 || reason >= 3) {
            angles.push_back(result.maxAngle);
            errors.push_back(result.maxError);
        }

        if (result.valid < 0.5f) continue;

        SparsePoint point;
        point.x = result.x;
        point.y = result.y;
        point.z = result.z;
        point.meanError = result.meanError;
        point.observations = tracks[i];

        errorSum += result.meanError;
        lengthSum += tracks[i].size();
        lengthHistogram[std::min<size_t>(tracks[i].size(), 6)]++;

        model.points.push_back(std::move(point));
    }

    std::cout << "Rejected: " << rejected[1] << " at infinity, " << rejected[2] << " behind a camera, "
        << rejected[3] << " reprojection error, " << rejected[4] << " small angle" << std::endl;

    if (!angles.empty()) {
        std::cout << "Median triangulation angle " << median(angles) << " deg, median max reprojection error "
            << median(errors) << " px (tracks in front of the cameras)" << std::endl;
    }

    if (model.points.empty()) {
        std::cout << "ERROR: no track survived triangulation." << std::endl;
        return false;
    }

    std::cout << "Triangulation: " << model.points.size() << " / " << tracks.size()
        << " points kept, mean reprojection error "
        << errorSum / static_cast<double>(model.points.size()) << " px, mean track length "
        << static_cast<double>(lengthSum) / static_cast<double>(model.points.size()) << std::endl;

    std::cout << "Track lengths:";
    for (const auto& [length, count] : lengthHistogram) {
        std::cout << "  " << length << (length == 6 ? "+" : "") << " views: " << count;
    }
    std::cout << std::endl;


    // ---------Colour and save---------
    if (config.colorize) {
        std::cout << "Triangulation: sampling point colours from the photos..." << std::endl;
        colorizePoints(model, features);
    }

    const fs::path folder(Settings::triangulationFolder);

    const bool saved = Triangulator::save((folder / "sparse.bin").string(), model)
        && Triangulator::savePointsPly((folder / "points.ply").string(), model)
        && Triangulator::saveCamerasPly((folder / "cameras.ply").string(), model);

    if (saved) {
        std::cout << "Saved " << (folder / "sparse.bin").string() << ", points.ply and cameras.ply" << std::endl;
    } else {
        std::cout << "ERROR: Failed while writing the triangulation output!" << std::endl;
    }

    std::cout << "==================================================" << std::endl;

    return saved;
}
