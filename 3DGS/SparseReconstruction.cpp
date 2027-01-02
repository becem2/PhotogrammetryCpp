#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "SparseReconstruction.h"

#include "BundleAdjustment.h"
#include "Function.h"
#include "Geometry.h"
#include "PoseEstimation.h"
#include "Settings.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <map>
#include <random>
#include <unordered_map>


namespace
{
    constexpr double kPi = 3.14159265358979323846;

    using Vec3 = std::array<double, 3>;
    using Mat3 = std::array<double, 9>;   // row-major


    //-----------Small linear algebra (double)---------//

    Mat3 multiply(const Mat3& a, const Mat3& b)
    {
        Mat3 r{};
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                r[i * 3 + j] = a[i * 3 + 0] * b[0 * 3 + j] + a[i * 3 + 1] * b[1 * 3 + j] + a[i * 3 + 2] * b[2 * 3 + j];
        return r;
    }

    Vec3 multiply(const Mat3& m, const Vec3& v)
    {
        return { m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
                 m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
                 m[6] * v[0] + m[7] * v[1] + m[8] * v[2] };
    }

    Mat3 transpose(const Mat3& m)
    {
        return { m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8] };
    }

    Mat3 rotationFromVector(const Vec3& w)
    {
        const double theta = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
        const Mat3 K = { 0.0, -w[2], w[1], w[2], 0.0, -w[0], -w[1], w[0], 0.0 };
        const Mat3 K2 = multiply(K, K);

        const double a = theta < 1e-8 ? 1.0 - theta * theta / 6.0 : std::sin(theta) / theta;
        const double b = theta < 1e-8 ? 0.5 - theta * theta / 24.0 : (1.0 - std::cos(theta)) / (theta * theta);

        Mat3 R{};
        for (int i = 0; i < 9; i++) R[i] = (i % 4 == 0 ? 1.0 : 0.0) + a * K[i] + b * K2[i];
        return R;
    }

    // Solves the symmetric positive definite n x n system A x = b in place.
    bool solveSymmetric(std::vector<double>& A, std::vector<double>& b, int n)
    {
        for (int j = 0; j < n; j++) {
            double d = A[j * n + j];
            for (int k = 0; k < j; k++) d -= A[j * n + k] * A[j * n + k];
            if (!(d > 1e-300)) return false;
            const double l = std::sqrt(d);
            A[j * n + j] = l;
            for (int i = j + 1; i < n; i++) {
                double v = A[i * n + j];
                for (int k = 0; k < j; k++) v -= A[i * n + k] * A[j * n + k];
                A[i * n + j] = v / l;
            }
        }
        for (int i = 0; i < n; i++) {
            double v = b[i];
            for (int k = 0; k < i; k++) v -= A[i * n + k] * b[k];
            b[i] = v / A[i * n + i];
        }
        for (int i = n - 1; i >= 0; i--) {
            double v = b[i];
            for (int k = i + 1; k < n; k++) v -= A[k * n + i] * b[k];
            b[i] = v / A[i * n + i];
        }
        return true;
    }

    // Eigenvector of the smallest eigenvalue of a symmetric 4x4 matrix (Jacobi).
    std::array<double, 4> smallestEigenvector4(std::array<double, 16> A)
    {
        std::array<double, 16> V{};
        for (int i = 0; i < 4; i++) V[i * 4 + i] = 1.0;

        for (int sweep = 0; sweep < 50; sweep++) {
            double off = 0.0;
            for (int p = 0; p < 4; p++)
                for (int q = p + 1; q < 4; q++) off += A[p * 4 + q] * A[p * 4 + q];
            if (off < 1e-30) break;

            for (int p = 0; p < 4; p++) {
                for (int q = p + 1; q < 4; q++) {
                    const double apq = A[p * 4 + q];
                    if (std::fabs(apq) < 1e-300) continue;

                    const double theta = (A[q * 4 + q] - A[p * 4 + p]) / (2.0 * apq);
                    const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                    const double c = 1.0 / std::sqrt(t * t + 1.0);
                    const double s = t * c;

                    for (int k = 0; k < 4; k++) {
                        const double akp = A[k * 4 + p], akq = A[k * 4 + q];
                        A[k * 4 + p] = c * akp - s * akq;
                        A[k * 4 + q] = s * akp + c * akq;
                    }
                    for (int k = 0; k < 4; k++) {
                        const double apk = A[p * 4 + k], aqk = A[q * 4 + k];
                        A[p * 4 + k] = c * apk - s * aqk;
                        A[q * 4 + k] = s * apk + c * aqk;
                    }
                    for (int k = 0; k < 4; k++) {
                        const double vkp = V[k * 4 + p], vkq = V[k * 4 + q];
                        V[k * 4 + p] = c * vkp - s * vkq;
                        V[k * 4 + q] = s * vkp + c * vkq;
                    }
                }
            }
        }

        int best = 0;
        for (int i = 1; i < 4; i++) {
            if (A[i * 4 + i] < A[best * 4 + best]) best = i;
        }
        return { V[0 * 4 + best], V[1 * 4 + best], V[2 * 4 + best], V[3 * 4 + best] };
    }


    //-----------Cameras in double precision---------//

    struct Camera
    {
        Mat3 R{ 1, 0, 0, 0, 1, 0, 0, 0, 1 };
        Vec3 t{};
        double fx = 0, fy = 0, cx = 0, cy = 0;
        bool registered = false;
    };

    Vec3 centre(const Camera& c)
    {
        const Vec3 v = multiply(transpose(c.R), c.t);
        return { -v[0], -v[1], -v[2] };
    }

    // Reprojection error in pixels; negative when the point is behind the camera.
    double reprojection(const Camera& c, const Vec3& X, double u, double v)
    {
        const Vec3 Xc = multiply(c.R, X);
        const double z = Xc[2] + c.t[2];
        if (z <= 1e-9) return -1.0;

        const double du = c.fx * (Xc[0] + c.t[0]) / z + c.cx - u;
        const double dv = c.fy * (Xc[1] + c.t[1]) / z + c.cy - v;
        return std::sqrt(du * du + dv * dv);
    }


    //-----------Pairwise poses---------//

    struct PoseEdge
    {
        int camera0 = -1;
        int camera1 = -1;
        PoseResult pose;
    };

    struct UnionFind
    {
        std::vector<int> parent;

        int add() { parent.push_back(static_cast<int>(parent.size())); return parent.back(); }

        int find(int x)
        {
            while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
            return x;
        }

        void unite(int a, int b)
        {
            a = find(a);
            b = find(b);
            if (a != b) parent[std::max(a, b)] = std::min(a, b);
        }
    };

    uint64_t key(uint32_t camera, uint32_t feature)
    {
        return (static_cast<uint64_t>(camera) << 32) | feature;
    }


    //-----------The incremental reconstruction---------//

    class Reconstruction
    {
    public:

        Reconstruction(const SparseReconstructionConfig& config) : config(config) {}

        bool load();
        bool initialize();
        void grow();
        bool finish();

        // Focal length after bundle adjustment / the one the poses were made with.
        double focalScale() const { return focalScaleTotal; }
        int registered() const { return registeredCount(); }

    private:

        struct Correspondence
        {
            Vec3 X;
            double u, v;
            int point;
            uint32_t feature;
        };

        int triangulateTracksOf(int camera);
        bool triangulateTrack(int track);
        bool registerCamera(int camera, int& inliers);
        bool estimatePose(const std::vector<Correspondence>& matches, const Mat3& rotation,
            Camera& camera, std::vector<char>& inlier);
        void refinePose(const std::vector<Correspondence>& matches, const std::vector<char>& inlier, Camera& camera);
        void adjust(bool final);
        void syncToModel();
        void syncFromModel();
        int registeredCount() const;

        SparseReconstructionConfig config;

        SparseModel model;
        std::vector<Camera> cameras;
        std::vector<SuperPointFeatures> features;
        std::vector<PoseEdge> edges;

        std::vector<std::vector<TrackObservation>> tracks;
        std::unordered_map<uint64_t, int> trackOf;       // (camera, feature) -> track
        std::vector<int> pointOfTrack;                   // track -> model.points index, -1 = none

        std::vector<int> failures;                       // failed registration attempts per camera
        std::vector<int> visibleAtFailure;               // model points it saw at its last failed attempt
        int registeredAtLastAdjustment = 0;
        double focalScaleTotal = 1.0;
        std::mt19937 random{ 12345u };
    };


    bool Reconstruction::load()
    {
        namespace fs = std::filesystem;

        if (!fs::exists(Settings::poseFolder)) {
            std::cout << "ERROR: run Camera Pose first (missing pose folder)." << std::endl;
            return false;
        }

        std::map<std::string, int> cameraIndex;

        for (const auto& entry : fs::directory_iterator(Settings::poseFolder)) {
            const std::string name = entry.path().filename().string();
            const std::string suffix = "_pose.bin";
            if (!entry.is_regular_file() || name.size() <= suffix.size() ||
                name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) {
                continue;
            }

            PoseEdge edge;
            if (!PoseEstimator::load(entry.path().string(), edge.pose) || edge.pose.points.empty()) continue;

            cameraIndex.emplace(edge.pose.image0, 0);
            cameraIndex.emplace(edge.pose.image1, 0);
            edges.push_back(std::move(edge));
        }

        if (edges.empty()) {
            std::cout << "ERROR: no pose files found in " << Settings::poseFolder << std::endl;
            return false;
        }

        for (auto& [name, index] : cameraIndex) {
            index = static_cast<int>(model.cameras.size());
            SparseCamera camera;
            camera.name = name;
            model.cameras.push_back(camera);
        }

        cameras.resize(model.cameras.size());
        failures.assign(model.cameras.size(), 0);

        for (PoseEdge& edge : edges) {
            edge.camera0 = cameraIndex[edge.pose.image0];
            edge.camera1 = cameraIndex[edge.pose.image1];

            const float* K[2] = { edge.pose.K0, edge.pose.K1 };
            const int index[2] = { edge.camera0, edge.camera1 };

            for (int k = 0; k < 2; k++) {
                Camera& camera = cameras[index[k]];
                if (camera.fx != 0.0) continue;
                camera.fx = K[k][0];
                camera.fy = K[k][4];
                camera.cx = K[k][2];
                camera.cy = K[k][5];
            }
        }

        // ---- keypoints ----
        features.resize(model.cameras.size());
        for (size_t c = 0; c < model.cameras.size(); c++) {
            const std::string path =
                (fs::path(Settings::featureFolder) / (model.cameras[c].name + "_superpoint.bin")).string();

            if (!Geometry::loadFeatures(path, features[c])) {
                std::cout << "Sparse: missing features for '" << model.cameras[c].name << "', camera skipped." << std::endl;
                failures[c] = 1000;
            }
        }

        // ---- tracks: union of every pose's verified points ----
        UnionFind unionFind;
        std::unordered_map<uint64_t, int> nodeOf;
        std::vector<TrackObservation> nodes;

        auto node = [&](int camera, uint32_t feature) {
            const uint64_t k = key(static_cast<uint32_t>(camera), feature);
            const auto found = nodeOf.find(k);
            if (found != nodeOf.end()) return found->second;
            const int id = unionFind.add();
            nodeOf.emplace(k, id);
            nodes.push_back({ static_cast<uint32_t>(camera), feature });
            return id;
        };

        // A track may see each photo once. One wrong match would join two tracks
        // that both see the same photo; that join is refused instead of throwing
        // the merged track away, which with densely matched photos (video, all
        // pairs) would lose most of the points. The pairs with the most verified
        // points go first, so the most reliable matches shape the tracks.
        std::vector<size_t> order(edges.size());
        for (size_t e = 0; e < order.size(); e++) order[e] = e;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return edges[a].pose.points.size() > edges[b].pose.points.size();
        });

        std::vector<std::vector<int>> members;   // per root: its nodes, sorted by camera
        size_t refused = 0;

        auto memberNode = [&](int camera, uint32_t feature) {
            const int id = node(camera, feature);
            if (id >= static_cast<int>(members.size())) members.push_back({ id });
            return id;
        };

        auto byCamera = [&](int a, int b) { return nodes[a].camera < nodes[b].camera; };

        for (size_t e : order) {
            const PoseEdge& edge = edges[e];
            for (const ReconstructedPoint& point : edge.pose.points) {
                const int n0 = memberNode(edge.camera0, point.index0);
                const int n1 = memberNode(edge.camera1, point.index1);
                const int a = unionFind.find(n0);
                const int b = unionFind.find(n1);
                if (a == b) continue;

                std::vector<int> merged;
                std::merge(members[a].begin(), members[a].end(), members[b].begin(), members[b].end(),
                    std::back_inserter(merged), byCamera);

                bool conflict = false;
                for (size_t i = 1; i < merged.size() && !conflict; i++) {
                    conflict = nodes[merged[i]].camera == nodes[merged[i - 1]].camera;
                }
                if (conflict) { refused++; continue; }

                unionFind.unite(a, b);
                const int root = unionFind.find(a);
                members[a].clear();
                members[b].clear();
                members[root] = std::move(merged);
            }
        }

        for (const std::vector<int>& group : members) {
            std::vector<TrackObservation> track;
            for (int id : group) {
                if (nodes[id].feature < features[nodes[id].camera].count()) track.push_back(nodes[id]);
            }
            if (track.size() < 2) continue;

            const int id = static_cast<int>(tracks.size());
            for (const TrackObservation& o : track) trackOf.emplace(key(o.camera, o.feature), id);
            tracks.push_back(std::move(track));
        }

        pointOfTrack.assign(tracks.size(), -1);

        std::cout << "Sparse: " << edges.size() << " pairwise poses, " << model.cameras.size() << " images, "
            << tracks.size() << " tracks (" << refused << " contradicting matches ignored)" << std::endl;

        return !tracks.empty();
    }


    // Starts the model from a pair with many verified points whose rays meet at
    // a wide angle (depth is then well determined). A pair whose points mostly
    // fail triangulation has a bad pose, so the next best one is tried.
    bool Reconstruction::initialize()
    {
        struct Candidate
        {
            int edge;
            double angle;
            double score;
        };
        std::vector<Candidate> candidates;

        for (int e = 0; e < static_cast<int>(edges.size()); e++) {
            const PoseResult& pose = edges[e].pose;
            if (failures[edges[e].camera0] >= 1000 || failures[edges[e].camera1] >= 1000) continue;

            // Camera 1 centre in camera 0's frame: -R^T t
            Mat3 R;
            for (int i = 0; i < 9; i++) R[i] = pose.R[i];
            const Vec3 Rt = multiply(transpose(R), Vec3{ pose.t[0], pose.t[1], pose.t[2] });
            const Vec3 C1 = { -Rt[0], -Rt[1], -Rt[2] };

            std::vector<double> angles;
            for (const ReconstructedPoint& p : pose.points) {
                const Vec3 a = { p.x, p.y, p.z };
                const Vec3 b = { p.x - C1[0], p.y - C1[1], p.z - C1[2] };
                const double na = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
                const double nb = std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
                if (na <= 0.0 || nb <= 0.0) continue;
                const double c = std::clamp((a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (na * nb), -1.0, 1.0);
                angles.push_back(std::acos(c) * 180.0 / kPi);
            }
            if (angles.empty()) continue;

            std::nth_element(angles.begin(), angles.begin() + static_cast<std::ptrdiff_t>(angles.size() / 2), angles.end());
            const double angle = angles[angles.size() / 2];

            // Beyond 15 degrees a wider angle adds little
            if (angle >= config.minInitialAngle) {
                candidates.push_back({ e, angle, static_cast<double>(pose.points.size()) * std::min(angle, 15.0) });
            }
        }

        if (candidates.empty())
 {
            std::cout << "ERROR: no pair has a median triangulation angle of at least "
                << config.minInitialAngle << " degrees." << std::endl;
            return false;
        }

        std::sort(candidates.begin(), candidates.end(),
            [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
        if (candidates.size() > 30) candidates.resize(30);

        auto start = [&](const Candidate& candidate) {
            const PoseEdge& edge = edges[candidate.edge];
            model.points.clear();
            std::fill(pointOfTrack.begin(), pointOfTrack.end(), -1);
            for (Camera& c : cameras) c.registered = false;

            Camera& c0 = cameras[edge.camera0];
            Camera& c1 = cameras[edge.camera1];
            c0.registered = c1.registered = true;
            c0.R = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
            c0.t = {};
            for (int i = 0; i < 9; i++) c1.R[i] = edge.pose.R[i];
            for (int i = 0; i < 3; i++) c1.t[i] = edge.pose.t[i];
            return triangulateTracksOf(edge.camera1);
        };

        size_t chosen = 0;
        int created = 0;
        for (size_t i = 0; i < candidates.size(); i++) {
            const int count = start(candidates[i]);
            if (count > created) { created = count; chosen = i; }
            if (count >= 30 && count * 2 >= static_cast<int>(edges[candidates[i].edge].pose.points.size())) break;
        }
        created = start(candidates[chosen]);

        const PoseEdge& edge = edges[candidates[chosen].edge];
        std::cout << "Sparse: initial pair '" << model.cameras[edge.camera0].name << "' - '"
            << model.cameras[edge.camera1].name << "', " << edge.pose.points.size() << " verified points, median angle "
            << candidates[chosen].angle << " deg, " << created << " points triangulated" << std::endl;

        if (created < config.minCorrespondences) {
            std::cout << "ERROR: the initial pair gave too few points." << std::endl;
            return false;
        }

        adjust(false);
        return true;
    }


    // Triangulates every track that has no point yet and sees `camera` plus
    // at least one other registered camera. Returns the number created.
    int Reconstruction::triangulateTracksOf(int camera)
    {
        int created = 0;
        const uint32_t count = static_cast<uint32_t>(features[camera].count());
        for (uint32_t f = 0; f < count; f++) {
            const auto found = trackOf.find(key(static_cast<uint32_t>(camera), f));
            if (found == trackOf.end() || pointOfTrack[found->second] >= 0) continue;
            if (triangulateTrack(found->second)) created++;
        }

        return created;
    }


    // Linear (DLT) triangulation over the registered views of a track, then
    // the Triangulation stage's checks: in front of every camera, every
    // observation within the reprojection limit, and a large enough angle.
    bool Reconstruction::triangulateTrack(int track)
    {
        std::vector<TrackObservation> views;
        for (const TrackObservation& o : tracks[track]) {
            if (cameras[o.camera].registered) views.push_back(o);
        }
        if (views.size() < 2) return false;

        const size_t allViews = views.size();

        for (;;) {
            // Relative to the first view's centre, for conditioning.
            const Vec3 origin = centre(cameras[views[0].camera]);

            std::array<double, 16> AtA{};
            for (const TrackObservation& o : views) {
                const Camera& c = cameras[o.camera];
                const Keypoint& kp = features[o.camera].keypoints[o.feature];
                const double xn = (kp.x - c.cx) / c.fx;
                const double yn = (kp.y - c.cy) / c.fy;

                // P = [R | t + R origin] in the shifted frame
                const Vec3 Ro = multiply(c.R, origin);
                double P[12];
                for (int r = 0; r < 3; r++) {
                    for (int k = 0; k < 3; k++) P[r * 4 + k] = c.R[r * 3 + k];
                    P[r * 4 + 3] = c.t[r] + Ro[r];
                }

                double rows[2][4];
                for (int k = 0; k < 4; k++) {
                    rows[0][k] = xn * P[8 + k] - P[0 + k];
                    rows[1][k] = yn * P[8 + k] - P[4 + k];
                }

                // Normalise each row so every view weighs the same
                for (auto& row : rows) {
                    const double n = std::sqrt(row[0] * row[0] + row[1] * row[1] + row[2] * row[2] + row[3] * row[3]);
                    if (n > 0.0) for (double& v : row) v /= n;
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++) AtA[i * 4 + j] += row[i] * row[j];
                }
            }

            const std::array<double, 4> h = smallestEigenvector4(AtA);
            if (std::fabs(h[3]) < 1e-12) return false;

            const Vec3 X = { h[0] / h[3] + origin[0], h[1] / h[3] + origin[1], h[2] / h[3] + origin[2] };

            // One wrong match must not cost the whole point: drop the worst view
            // and solve again, as long as at least half of the views remain.
            double errorSum = 0.0, worst = 0.0;
            size_t worstView = 0;
            for (size_t i = 0; i < views.size(); i++) {
                const Keypoint& kp = features[views[i].camera].keypoints[views[i].feature];
                double e = reprojection(cameras[views[i].camera], X, kp.x, kp.y);
                if (e < 0.0) e = 1e9;   // behind the camera
                if (e > worst) { worst = e; worstView = i; }
                errorSum += e;
            }
            if (worst > config.maxReprojectionError) {
                if (views.size() < 3 || 2 * (views.size() - 1) < allViews) return false;
                views.erase(views.begin() + static_cast<std::ptrdiff_t>(worstView));
                continue;
            }

            double maxAngle = 0.0;
            for (size_t i = 0; i < views.size(); i++) {
                const Vec3 a0 = centre(cameras[views[i].camera]);
                const Vec3 a = { X[0] - a0[0], X[1] - a0[1], X[2] - a0[2] };
                for (size_t j = i + 1; j < views.size(); j++) {
                    const Vec3 b0 = centre(cameras[views[j].camera]);
                    const Vec3 b = { X[0] - b0[0], X[1] - b0[1], X[2] - b0[2] };
                    const double na = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
                    const double nb = std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
                    const double c = std::clamp((a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (na * nb), -1.0, 1.0);
                    maxAngle = std::max(maxAngle, std::acos(c) * 180.0 / kPi);
                }
            }
            if (maxAngle < config.minTriangulationAngle) return false;

            SparsePoint point;
            point.x = static_cast<float>(X[0]);
            point.y = static_cast<float>(X[1]);
            point.z = static_cast<float>(X[2]);
            point.meanError = static_cast<float>(errorSum / static_cast<double>(views.size()));
            point.observations = views;

            pointOfTrack[track] = static_cast<int>(model.points.size());
            model.points.push_back(std::move(point));
            return true;
        }
    }


    // Translation by RANSAC with a known rotation: for a normalised keypoint
    // (x, y) and Y = R X, each 2D-3D match gives two linear equations in t,
    //   -t1 + x t3 = Y1 - x Y3,   -t2 + y t3 = Y2 - y Y3,
    // so two matches make a hypothesis.
    bool Reconstruction::estimatePose(const std::vector<Correspondence>& matches, const Mat3& rotation,
        Camera& camera, std::vector<char>& inlier)
    {
        const size_t n = matches.size();

        auto solveTranslation = [&](const std::vector<size_t>& subset, Vec3& t) {
            std::vector<double> A(9, 0.0), b(3, 0.0);

            for (size_t i : subset) {
                const Correspondence& m = matches[i];
                const double x = (m.u - camera.cx) / camera.fx;
                const double y = (m.v - camera.cy) / camera.fy;
                const Vec3 Y = multiply(rotation, m.X);

                const double rows[2][3] = { { -1.0, 0.0, x }, { 0.0, -1.0, y } };
                const double rhs[2] = { Y[0] - x * Y[2], Y[1] - y * Y[2] };

                for (int r = 0; r < 2; r++) {
                    for (int a = 0; a < 3; a++) {
                        b[a] += rows[r][a] * rhs[r];
                        for (int c = 0; c < 3; c++) A[a * 3 + c] += rows[r][a] * rows[r][c];
                    }
                }
            }

            if (!solveSymmetric(A, b, 3)) return false;
            t = { b[0], b[1], b[2] };
            return true;
        };

        auto countInliers = [&](const Camera& candidate, std::vector<char>& flags, double threshold) {
            int count = 0;
            flags.assign(n, 0);
            for (size_t i = 0; i < n; i++) {
                const double e = reprojection(candidate, matches[i].X, matches[i].u, matches[i].v);
                if (e >= 0.0 && e <= threshold) { flags[i] = 1; count++; }
            }
            return count;
        };

        // The rotation prior comes from one pairwise pose: with this narrow a
        // lens (fx ~ 8,500 px) a 0.1 degree error already moves points by
        // ~15 px, so hypotheses are scored loosely and the threshold tightens
        // while all six parameters are refined.
        const double looseThreshold = 5.0 * config.pnpThreshold;

        int bestCount = -1;
        Camera best = camera;
        std::vector<char> flags;
        std::uniform_int_distribution<size_t> pick(0, n - 1);

        for (int iteration = 0; iteration < config.pnpIterations; iteration++) {
            const size_t i = pick(random);
            size_t j = pick(random);
            if (i == j) continue;

            Vec3 t;
            if (!solveTranslation({ i, j }, t)) continue;

            Camera candidate = camera;
            candidate.R = rotation;
            candidate.t = t;

            const int count = countInliers(candidate, flags, looseThreshold);
            if (count > bestCount) {
                bestCount = count;
                best = candidate;
                inlier = flags;
            }
        }

        if (bestCount < config.minInliers) return false;

        // Least squares on the inliers, then all six parameters together.
        std::vector<size_t> subset;
        for (size_t i = 0; i < n; i++) if (inlier[i]) subset.push_back(i);
        Vec3 t;
        if (solveTranslation(subset, t)) best.t = t;

        for (double threshold : { 2.0 * config.pnpThreshold, config.pnpThreshold, config.pnpThreshold }) {
            refinePose(matches, inlier, best);
            countInliers(best, inlier, threshold);
        }

        int count = 0;
        for (char f : inlier) count += f;
        if (count < config.minInliers) return false;

        camera = best;
        return true;
    }


    // Gauss-Newton with damping on the reprojection error of the inliers,
    // over rotation (R <- exp(w) R) and translation.
    void Reconstruction::refinePose(const std::vector<Correspondence>& matches, const std::vector<char>& inlier,
        Camera& camera)
    {
        auto cost = [&](const Camera& c) {
            double sum = 0.0;
            for (size_t i = 0; i < matches.size(); i++) {
                if (!inlier[i]) continue;
                const double e = reprojection(c, matches[i].X, matches[i].u, matches[i].v);
                sum += e < 0.0 ? 1e6 : e * e;
            }
            return sum;
        };

        double current = cost(camera);
        double lambda = 1e-3;

        for (int iteration = 0; iteration < 20; iteration++) {
            std::vector<double> H(36, 0.0), g(6, 0.0);

            for (size_t i = 0; i < matches.size(); i++) {
                if (!inlier[i]) continue;

                const Vec3 a = multiply(camera.R, matches[i].X);
                const Vec3 Xc = { a[0] + camera.t[0], a[1] + camera.t[1], a[2] + camera.t[2] };
                if (Xc[2] <= 1e-9) continue;

                const double z = Xc[2];
                const double r[2] = { camera.fx * Xc[0] / z + camera.cx - matches[i].u,
                                      camera.fy * Xc[1] / z + camera.cy - matches[i].v };
                const double D[2][3] = { { camera.fx / z, 0.0, -camera.fx * Xc[0] / (z * z) },
                                         { 0.0, camera.fy / z, -camera.fy * Xc[1] / (z * z) } };
                const double S[3][3] = { { 0.0, a[2], -a[1] }, { -a[2], 0.0, a[0] }, { a[1], -a[0], 0.0 } };

                double J[2][6];
                for (int row = 0; row < 2; row++) {
                    for (int k = 0; k < 3; k++) {
                        J[row][k] = D[row][0] * S[0][k] + D[row][1] * S[1][k] + D[row][2] * S[2][k];
                        J[row][3 + k] = D[row][k];
                    }
                }

                for (int p = 0; p < 6; p++) {
                    g[p] += J[0][p] * r[0] + J[1][p] * r[1];
                    for (int q = 0; q < 6; q++) H[p * 6 + q] += J[0][p] * J[0][q] + J[1][p] * J[1][q];
                }
            }

            bool improved = false;
            for (int attempt = 0; attempt < 8 && !improved; attempt++) {
                std::vector<double> A = H, step(6);
                for (int p = 0; p < 6; p++) {
                    A[p * 6 + p] += lambda * std::max(H[p * 6 + p], 1e-9);
                    step[p] = -g[p];
                }
                if (!solveSymmetric(A, step, 6)) { lambda *= 10.0; continue; }

                Camera candidate = camera;
                candidate.R = multiply(rotationFromVector({ step[0], step[1], step[2] }), camera.R);
                for (int k = 0; k < 3; k++) candidate.t[k] += step[3 + k];

                const double next = cost(candidate);
                if (next < current) {
                    const double gain = (current - next) / std::max(current, 1e-30);
                    camera = candidate;
                    current = next;
                    lambda = std::max(lambda / 3.0, 1e-9);
                    improved = true;
                    if (gain < 1e-10) return;
                } else {
                    lambda *= 5.0;
                }
            }

            if (!improved) return;
        }
    }


    bool Reconstruction::registerCamera(int camera, int& inliers)
    {
        inliers = 0;

        // ---- 2D-3D matches: this camera's keypoints whose track has a point ----
        std::vector<Correspondence> matches;
        const uint32_t count = static_cast<uint32_t>(features[camera].count());

        for (uint32_t f = 0; f < count; f++) {
            const auto found = trackOf.find(key(static_cast<uint32_t>(camera), f));
            if (found == trackOf.end()) continue;
            const int p = pointOfTrack[found->second];
            if (p < 0) continue;

            const SparsePoint& point = model.points[p];
            const Keypoint& kp = features[camera].keypoints[f];
            matches.push_back({ { point.x, point.y, point.z }, kp.x, kp.y, p, f });
        }

        if (static_cast<int>(matches.size()) < config.minCorrespondences) return false;

        // ---- try the rotation from every pairwise pose to a registered camera ----
        Camera best = cameras[camera];
        std::vector<char> bestInliers;
        int bestCount = -1;

        for (const PoseEdge& edge : edges) {
            int other = -1;
            Mat3 Rrel;

            if (edge.camera1 == camera && cameras[edge.camera0].registered) {
                other = edge.camera0;
                for (int i = 0; i < 9; i++) Rrel[i] = edge.pose.R[i];              // other -> camera
            } else if (edge.camera0 == camera && cameras[edge.camera1].registered) {
                other = edge.camera1;
                Mat3 R;
                for (int i = 0; i < 9; i++) R[i] = edge.pose.R[i];
                Rrel = transpose(R);                                               // other -> camera
            } else {
                continue;
            }

            Camera candidate = cameras[camera];
            std::vector<char> flags;
            if (!estimatePose(matches, multiply(Rrel, cameras[other].R), candidate, flags)) continue;

            int n = 0;
            for (char f : flags) n += f;
            if (n > bestCount) {
                bestCount = n;
                best = candidate;
                bestInliers = flags;
            }
        }

        if (bestCount < config.minInliers) return false;

        best.registered = true;
        cameras[camera] = best;
        inliers = bestCount;

        // ---- extend the points it sees ----
        for (size_t i = 0; i < matches.size(); i++) {
            if (!bestInliers[i]) continue;
            SparsePoint& point = model.points[matches[i].point];

            bool present = false;
            for (const TrackObservation& o : point.observations) present |= static_cast<int>(o.camera) == camera;
            if (!present) point.observations.push_back({ static_cast<uint32_t>(camera), matches[i].feature });
        }

        return true;
    }


    void Reconstruction::syncToModel()
    {
        for (size_t c = 0; c < cameras.size(); c++) {
            SparseCamera& out = model.cameras[c];
            const Camera& in = cameras[c];
            for (int i = 0; i < 9; i++) out.R[i] = static_cast<float>(in.R[i]);
            for (int i = 0; i < 3; i++) out.t[i] = static_cast<float>(in.t[i]);
            out.fx = static_cast<float>(in.fx);
            out.fy = static_cast<float>(in.fy);
            out.cx = static_cast<float>(in.cx);
            out.cy = static_cast<float>(in.cy);
            out.registered = in.registered;
        }
    }

    // Bundle adjustment removes points and observations, so the track ->
    // point links are rebuilt from the observations that remain.
    void Reconstruction::syncFromModel()
    {
        for (size_t c = 0; c < cameras.size(); c++) {
            const SparseCamera& in = model.cameras[c];
            Camera& out = cameras[c];
            for (int i = 0; i < 9; i++) out.R[i] = in.R[i];
            for (int i = 0; i < 3; i++) out.t[i] = in.t[i];
            out.fx = in.fx;
            out.fy = in.fy;
        }

        std::fill(pointOfTrack.begin(), pointOfTrack.end(), -1);
        for (int p = 0; p < static_cast<int>(model.points.size()); p++) {
            const TrackObservation& o = model.points[p].observations.front();
            const auto found = trackOf.find(key(o.camera, o.feature));
            if (found != trackOf.end()) pointOfTrack[found->second] = p;
        }
    }

    void Reconstruction::adjust(bool final)
    {
        BundleAdjustmentConfig ba;
        ba.verbose = final;
        if (!final) {
            ba.rounds = 1;
            ba.maxIterations = 15;
        }

        // An estimated focal length is refined with the cameras, once there are
        // enough of them to tell it apart from the scene's depth.
        ba.refineFocal = config.refineFocal && registeredCount() >= config.minCamerasForFocal;

        syncToModel();

        BundleAdjustmentReport report;
        if (!bundleAdjust(model, features, ba, report)) return;
        focalScaleTotal *= report.focalScale;

        // A camera left without observations is no longer registered.
        for (size_t c = 0; c < cameras.size(); c++) {
            if (cameras[c].registered && !model.cameras[c].registered) {
                cameras[c].registered = false;
                failures[c]++;
            }
        }

        syncFromModel();
        registeredAtLastAdjustment = registeredCount();

        std::cout << "Sparse: bundle adjustment" << (final ? " (final)" : "") << ", RMS " << report.rmsBefore
            << " -> " << report.rmsAfter << " px, " << model.points.size() << " points" << std::endl;
    }

    int Reconstruction::registeredCount() const
    {
        int n = 0;
        for (const Camera& c : cameras) n += c.registered ? 1 : 0;
        return n;
    }


    void Reconstruction::grow()
    {
        for (;;) {
            // ---- the unregistered camera that sees the most model points ----
            std::vector<int> visible(cameras.size(), 0);
            visibleAtFailure.resize(cameras.size(), 0);

            for (const SparsePoint& point : model.points) {
                const auto found = trackOf.find(key(point.observations.front().camera, point.observations.front().feature));
                if (found == trackOf.end()) continue;
                for (const TrackObservation& o : tracks[found->second]) {
                    if (!cameras[o.camera].registered) visible[o.camera]++;
                }
            }

            int next = -1;
            for (int c = 0; c < static_cast<int>(cameras.size()); c++) {
                if (cameras[c].registered || failures[c] >= 1000 || visible[c] < config.minCorrespondences) continue;
                // After two failures, only try again once it sees clearly more of the model.
                if (failures[c] >= 2 && visible[c] < visibleAtFailure[c] * 5 / 4 + 1) continue;
                if (next < 0 || visible[c] > visible[next]) next = c;
            }

            if (next < 0) {
                int closest = -1;
                for (int c = 0; c < static_cast<int>(cameras.size()); c++) {
                    if (cameras[c].registered || failures[c] >= 1000) continue;
                    if (closest < 0 || visible[c] > visible[closest]) closest = c;
                }
                if (closest >= 0) {
                    std::cout << "Sparse: stopped; the best remaining camera '" << model.cameras[closest].name
                        << "' sees " << visible[closest] << " model points (needs " << config.minCorrespondences
                        << (failures[closest] >= 2 ? ", and could not be placed" : "") << ")" << std::endl;
                }
                break;
            }

            int inliers = 0;
            if (!registerCamera(next, inliers)) {
                failures[next]++;
                visibleAtFailure[next] = visible[next];
                std::cout << "Sparse: could not register '" << model.cameras[next].name << "' ("
                    << visible[next] << " points visible)" << std::endl;
                continue;
            }

            const int created = triangulateTracksOf(next);

            std::cout << "Sparse: registered '" << model.cameras[next].name << "' (" << inliers << " / "
                << visible[next] << " inliers), " << created << " new points, " << registeredCount()
                << " cameras" << std::endl;

            if (registeredCount() >= registeredAtLastAdjustment * (1.0 + config.adjustmentGrowth) + 1) {
                adjust(false);
            }
        }
    }


    bool Reconstruction::finish()
    {
        adjust(true);

        const int registered = registeredCount();
        size_t observations = 0;
        for (const SparsePoint& p : model.points) observations += p.observations.size();

        std::cout << "\nSparse reconstruction summary:" << std::endl;
        std::cout << "  " << registered << " / " << cameras.size() << " cameras registered" << std::endl;
        std::cout << "  " << model.points.size() << " points, " << observations << " observations (mean track length "
            << (model.points.empty() ? 0.0 : static_cast<double>(observations) / static_cast<double>(model.points.size()))
            << ")" << std::endl;

        if (config.colorize) {
            std::cout << "Sparse: sampling point colours from the photos..." << std::endl;
            colorizeSparseModel(model, features);
        }

        namespace fs = std::filesystem;
        if (!Function::createDirectory(Settings::sparseFolder)) return false;
        const fs::path folder(Settings::sparseFolder);

        const bool saved = Triangulator::save((folder / "sparse.bin").string(), model)
            && Triangulator::savePointsPly((folder / "points.ply").string(), model)
            && Triangulator::saveCamerasPly((folder / "cameras.ply").string(), model);

        if (saved) {
            std::cout << "Saved " << (folder / "sparse.bin").string() << ", points.ply and cameras.ply" << std::endl;
        } else {
            std::cout << "ERROR: Failed while writing the sparse reconstruction!" << std::endl;
        }

        return saved;
    }
}


bool runSparseReconstructionMode()
{
    std::cout << "\n=============== Sparse Reconstruction Mode ===============" << std::endl;

    bool saved = false;

    // With an estimated focal length the pairwise poses are only as good as the
    // estimate. When the reconstruction moves it noticeably, the poses are made
    // again with the refined value and the model is rebuilt from them.
    constexpr int maxPasses = 3;

    for (int pass = 1; pass <= maxPasses; pass++) {
        double ratio = 0.0;
        const bool estimated = loadEstimatedFocal(ratio);

        SparseReconstructionConfig config;
        config.refineFocal = estimated;

        Reconstruction reconstruction(config);
        const bool ok = reconstruction.load() && reconstruction.initialize();
        if (ok) reconstruction.grow();
        saved = ok && reconstruction.finish();

        if (!saved || !estimated) break;

        const double refined = ratio * reconstruction.focalScale();
        std::cout << "Focal: " << ratio * 43.2666 << " mm refined to " << refined * 43.2666
            << " mm (35 mm equivalent)" << std::endl;

        if (std::fabs(reconstruction.focalScale() - 1.0) < 0.02 || pass == maxPasses) break;
        if (refined < 0.2 || refined > 8.0) {
            std::cout << "WARNING: that focal length is not plausible; pass --focal35 <mm> if you know it." << std::endl;
            break;
        }

        std::cout << "Sparse: rebuilding with the refined focal length (pass " << pass + 1 << ")" << std::endl;
        if (!runPoseMode(refined)) break;
    }

    std::cout << "==========================================================" << std::endl;
    return saved;
}
