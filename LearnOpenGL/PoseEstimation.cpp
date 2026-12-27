#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "PoseEstimation.h"

#include "Function.h"
#include "Settings.h"
#include "stb_image.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <thread>


namespace
{
    constexpr uint32_t kGeometryMagic = 0x47454F4D;   // "GEOM"
    constexpr uint32_t kPoseMagic = 0x504F5345;      // "POSE"
    constexpr uint32_t kVersion = 1;

    // Pose refinement: Cauchy loss scale and the inlier threshold on the
    // Sampson error (pixels, same as the geometry RANSAC threshold).
    constexpr double refineLossScale = 1.0;
    constexpr double refineInlierThreshold = 2.0;

    std::string lowerCase(std::string value)
    {
        std::transform(value.begin(), value.end(), value.begin(),
            [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return value;
    }

    std::string findImagePath(const std::string& name)
    {
        namespace fs = std::filesystem;

        std::string fallback;

        for (const auto& entry : fs::directory_iterator(Settings::imageFolder)) {
            if (!entry.is_regular_file()) continue;

            const std::string stem = entry.path().stem().string();

            if (stem == name) return entry.path().string();
            if (fallback.empty() && lowerCase(stem) == lowerCase(name)) fallback = entry.path().string();
        }

        return fallback;
    }


    //-----------Relative pose refinement (CPU, double precision)---------//
    //
    // The pose from F + K is only a starting point: F has 7 degrees of freedom,
    // a calibrated pair only 5, and forcing a noisy E onto the essential
    // manifold distorts R and t. Here R and the direction of t are refined
    // directly by Levenberg-Marquardt on the Sampson error in pixels of
    // F = K1^-T [t]x R K0^-1, with a Cauchy loss against remaining outliers.
    //
    // Parameters: R = exp([w]x) * R0 (3), t = normalize(t0 + a b1 + b b2) (2).
    // 5 x 5 normal equations with a numeric Jacobian: a few hundred
    // correspondences per pair, so the CPU is the right place for it.

    using Mat3 = std::array<double, 9>;

    struct PixelPair
    {
        double x0, y0, x1, y1;
    };

    Mat3 multiply(const Mat3& a, const Mat3& b)
    {
        Mat3 out{};
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                out[r * 3 + c] = a[r * 3 + 0] * b[0 * 3 + c] + a[r * 3 + 1] * b[1 * 3 + c] + a[r * 3 + 2] * b[2 * 3 + c];
            }
        }
        return out;
    }

    Mat3 transpose(const Mat3& m)
    {
        return { m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8] };
    }

    // Rodrigues: exp of the skew matrix of w
    Mat3 rotationFromVector(const double w[3])
    {
        const double theta = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
        const Mat3 K = { 0.0, -w[2], w[1], w[2], 0.0, -w[0], -w[1], w[0], 0.0 };
        const Mat3 K2 = multiply(K, K);

        // sin(theta)/theta and (1 - cos(theta))/theta^2, Taylor series near 0
        const double a = theta < 1e-8 ? 1.0 - theta * theta / 6.0 : std::sin(theta) / theta;
        const double b = theta < 1e-8 ? 0.5 - theta * theta / 24.0 : (1.0 - std::cos(theta)) / (theta * theta);

        Mat3 R{};
        for (int i = 0; i < 9; i++) R[i] = (i % 4 == 0 ? 1.0 : 0.0) + a * K[i] + b * K2[i];
        return R;
    }

    void normalize3(double v[3])
    {
        const double length = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        if (length > 0.0) { v[0] /= length; v[1] /= length; v[2] /= length; }
    }

    // Two unit vectors perpendicular to t (and to each other)
    void tangentBasis(const double t[3], double b1[3], double b2[3])
    {
        const double axis[3] = { std::fabs(t[0]) < 0.9 ? 1.0 : 0.0, std::fabs(t[0]) < 0.9 ? 0.0 : 1.0, 0.0 };

        b1[0] = t[1] * axis[2] - t[2] * axis[1];
        b1[1] = t[2] * axis[0] - t[0] * axis[2];
        b1[2] = t[0] * axis[1] - t[1] * axis[0];
        normalize3(b1);

        b2[0] = t[1] * b1[2] - t[2] * b1[1];
        b2[1] = t[2] * b1[0] - t[0] * b1[2];
        b2[2] = t[0] * b1[1] - t[1] * b1[0];
        normalize3(b2);
    }

    struct PoseModel
    {
        Mat3 R;
        double t[3];

        // Pose after a step of the 5 parameters
        PoseModel step(const double delta[5]) const
        {
            PoseModel next;
            next.R = multiply(rotationFromVector(delta), R);

            double b1[3], b2[3];
            tangentBasis(t, b1, b2);
            for (int i = 0; i < 3; i++) next.t[i] = t[i] + delta[3] * b1[i] + delta[4] * b2[i];
            normalize3(next.t);

            return next;
        }
    };

    // Signed Sampson error in pixels of every correspondence
    void sampsonResiduals(const PoseModel& pose, const Mat3& K0inv, const Mat3& K1inv,
        const std::vector<PixelPair>& pairs, std::vector<double>& residuals)
    {
        const double* t = pose.t;
        const Mat3 tx = { 0.0, -t[2], t[1], t[2], 0.0, -t[0], -t[1], t[0], 0.0 };
        const Mat3 F = multiply(transpose(K1inv), multiply(multiply(tx, pose.R), K0inv));

        residuals.resize(pairs.size());

        for (size_t i = 0; i < pairs.size(); i++) {
            const PixelPair& p = pairs[i];

            const double fx0 = F[0] * p.x0 + F[1] * p.y0 + F[2];
            const double fx1 = F[3] * p.x0 + F[4] * p.y0 + F[5];
            const double fx2 = F[6] * p.x0 + F[7] * p.y0 + F[8];

            const double ft0 = F[0] * p.x1 + F[3] * p.y1 + F[6];
            const double ft1 = F[1] * p.x1 + F[4] * p.y1 + F[7];

            const double numerator = p.x1 * fx0 + p.y1 * fx1 + fx2;
            const double denominator = fx0 * fx0 + fx1 * fx1 + ft0 * ft0 + ft1 * ft1;

            residuals[i] = denominator > 1e-30 ? numerator / std::sqrt(denominator) : 1e6;
        }
    }

    // Cauchy loss: rho(r) = c^2/2 log(1 + (r/c)^2), weight = 1 / (1 + (r/c)^2)
    double robustCost(const std::vector<double>& residuals, double c)
    {
        double cost = 0.0;
        for (double r : residuals) cost += 0.5 * c * c * std::log1p((r * r) / (c * c));
        return cost;
    }

    // Solves the 5 x 5 system A x = b (Gaussian elimination, partial pivoting)
    bool solve5(double A[25], double b[5], double x[5])
    {
        for (int col = 0; col < 5; col++) {
            int pivot = col;
            for (int r = col + 1; r < 5; r++) {
                if (std::fabs(A[r * 5 + col]) > std::fabs(A[pivot * 5 + col])) pivot = r;
            }
            if (std::fabs(A[pivot * 5 + col]) < 1e-300) return false;

            if (pivot != col) {
                for (int c = 0; c < 5; c++) std::swap(A[col * 5 + c], A[pivot * 5 + c]);
                std::swap(b[col], b[pivot]);
            }

            for (int r = col + 1; r < 5; r++) {
                const double factor = A[r * 5 + col] / A[col * 5 + col];
                for (int c = col; c < 5; c++) A[r * 5 + c] -= factor * A[col * 5 + c];
                b[r] -= factor * b[col];
            }
        }

        for (int r = 4; r >= 0; r--) {
            double value = b[r];
            for (int c = r + 1; c < 5; c++) value -= A[r * 5 + c] * x[c];
            x[r] = value / A[r * 5 + r];
        }
        return true;
    }

    struct RefineReport
    {
        double rmsBefore = 0.0;   // RMS Sampson error of the inliers, pixels
        double rmsAfter = 0.0;
        int iterations = 0;
    };

    // Refines pose in place. Returns the RMS before / after over the
    // correspondences within `inlierThreshold` of the respective model.
    RefineReport refinePose(PoseModel& pose, const Mat3& K0inv, const Mat3& K1inv,
        const std::vector<PixelPair>& pairs, double lossScale, double inlierThreshold)
    {
        auto inlierRms = [&](const std::vector<double>& residuals) {
            double sum = 0.0;
            int count = 0;
            for (double r : residuals) {
                if (std::fabs(r) < inlierThreshold) { sum += r * r; count++; }
            }
            return count > 0 ? std::sqrt(sum / count) : 0.0;
        };

        RefineReport report;
        std::vector<double> residuals;
        std::vector<double> plus;
        std::vector<double> minus;

        sampsonResiduals(pose, K0inv, K1inv, pairs, residuals);
        report.rmsBefore = inlierRms(residuals);

        double cost = robustCost(residuals, lossScale);
        double lambda = 1e-3;
        const size_t n = pairs.size();
        std::vector<double> jacobian(n * 5);

        for (int iteration = 0; iteration < 100; iteration++) {
            report.iterations = iteration + 1;

            // ---- numeric Jacobian (central differences) ----
            for (int k = 0; k < 5; k++) {
                double delta[5] = {};
                const double h = 1e-7;

                delta[k] = h;
                sampsonResiduals(pose.step(delta), K0inv, K1inv, pairs, plus);
                delta[k] = -h;
                sampsonResiduals(pose.step(delta), K0inv, K1inv, pairs, minus);

                for (size_t i = 0; i < n; i++) jacobian[i * 5 + k] = (plus[i] - minus[i]) / (2.0 * h);
            }

            // ---- IRLS normal equations: J^T W J and J^T W r ----
            double JtJ[25] = {};
            double Jtr[5] = {};

            for (size_t i = 0; i < n; i++) {
                const double r = residuals[i];
                const double weight = 1.0 / (1.0 + (r * r) / (lossScale * lossScale));
                const double* J = &jacobian[i * 5];

                for (int a = 0; a < 5; a++) {
                    Jtr[a] += weight * J[a] * r;
                    for (int b = 0; b < 5; b++) JtJ[a * 5 + b] += weight * J[a] * J[b];
                }
            }

            // ---- Levenberg-Marquardt step, retried with more damping ----
            bool improved = false;
            double stepSize = 0.0;

            for (int attempt = 0; attempt < 10 && !improved; attempt++) {
                double A[25];
                double b[5];
                double delta[5];

                for (int i = 0; i < 25; i++) A[i] = JtJ[i];
                for (int i = 0; i < 5; i++) {
                    A[i * 5 + i] += lambda * std::max(JtJ[i * 5 + i], 1e-12);
                    b[i] = -Jtr[i];
                }

                if (!solve5(A, b, delta)) { lambda *= 10.0; continue; }

                const PoseModel candidate = pose.step(delta);
                std::vector<double> candidateResiduals;
                sampsonResiduals(candidate, K0inv, K1inv, pairs, candidateResiduals);
                const double candidateCost = robustCost(candidateResiduals, lossScale);

                if (candidateCost < cost) {
                    stepSize = 0.0;
                    for (double d : delta) stepSize += d * d;

                    const double relative = (cost - candidateCost) / std::max(cost, 1e-30);

                    pose = candidate;
                    residuals.swap(candidateResiduals);
                    cost = candidateCost;
                    lambda = std::max(lambda / 3.0, 1e-9);
                    improved = true;

                    if (relative < 1e-10) stepSize = 0.0;
                } else {
                    lambda *= 4.0;
                }
            }

            if (!improved || stepSize < 1e-20) break;
        }

        report.rmsAfter = inlierRms(residuals);
        return report;
    }

    Mat3 inverseIntrinsics(const Intrinsics& K)
    {
        return { 1.0 / K.fx, 0.0, -K.cx / K.fx,
                 0.0, 1.0 / K.fy, -K.cy / K.fy,
                 0.0, 0.0, 1.0 };
    }


    //-----------Focal length from the photos (no EXIF)---------//
    //
    // A pair of photos taken with the right focal length fits a calibrated
    // pose (5 degrees of freedom) as well as the free fundamental matrix; with
    // a wrong one the matches cannot all be satisfied. So every candidate focal
    // length is tried on the most informative pairs, and the one with the
    // lowest total matching error wins. The focal length is a fraction of the
    // photo diagonal and shared by every photo without EXIF.

    constexpr double kFallbackFocalRatio = 0.65;   // 28 mm equivalent: a phone's main camera
    constexpr double kMinFocalRatio = 0.35;        // 15 mm equivalent
    constexpr double kMaxFocalRatio = 4.6;         // 200 mm equivalent
    constexpr int kFocalCandidates = 32;

    struct FocalPair
    {
        Mat3 F;
        std::vector<PixelPair> matches;
        ImageSize source0, source1, network0, network1;
        double knownRatio0 = 0.0, knownRatio1 = 0.0;   // > 0: this photo's focal length is known
        int photo0 = -1, photo1 = -1;
        double score = 0.0;
    };

    // One of the poses of E = [t]x R (Horn 1990: R = cof(E) - [t]x E for unit t).
    // Which of the four does not matter here: all have the same epipolar error.
    bool poseFromEssential(const Mat3& E, PoseModel& pose)
    {
        const double c[3][3] = { { E[0], E[3], E[6] }, { E[1], E[4], E[7] }, { E[2], E[5], E[8] } };   // columns
        double best = 0.0;
        for (int i = 0; i < 3; i++) {
            const double* a = c[i];
            const double* b = c[(i + 1) % 3];
            const double n[3] = { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
            const double length = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
            if (length > best) {
                best = length;
                for (int k = 0; k < 3; k++) pose.t[k] = n[k];
            }
        }
        if (best <= 0.0) return false;
        normalize3(pose.t);

        double norm = 0.0;
        for (double e : E) norm += e * e;
        const double scale = std::sqrt(2.0 / norm);
        Mat3 S;
        for (int i = 0; i < 9; i++) S[i] = E[i] * scale;

        const Mat3 cofactor = {
            S[4] * S[8] - S[5] * S[7], S[5] * S[6] - S[3] * S[8], S[3] * S[7] - S[4] * S[6],
            S[7] * S[2] - S[8] * S[1], S[8] * S[0] - S[6] * S[2], S[6] * S[1] - S[7] * S[0],
            S[1] * S[5] - S[2] * S[4], S[2] * S[3] - S[0] * S[5], S[0] * S[4] - S[1] * S[3] };
        const double* t = pose.t;
        const Mat3 tx = { 0.0, -t[2], t[1], t[2], 0.0, -t[0], -t[1], t[0], 0.0 };
        const Mat3 txS = multiply(tx, S);
        Mat3 R;
        for (int i = 0; i < 9; i++) R[i] = cofactor[i] - txS[i];

        // Nearest rotation is not needed, only a valid one: Gram-Schmidt on the rows.
        normalize3(&R[0]);
        const double d = R[0] * R[3] + R[1] * R[4] + R[2] * R[5];
        for (int k = 0; k < 3; k++) R[3 + k] -= d * R[k];
        normalize3(&R[3]);
        R[6] = R[1] * R[5] - R[2] * R[4];
        R[7] = R[2] * R[3] - R[0] * R[5];
        R[8] = R[0] * R[4] - R[1] * R[3];
        pose.R = R;
        return true;
    }

    // Matching error of one pair for a focal length: the best calibrated pose's
    // robust Sampson cost.
    double focalCost(const FocalPair& pair, double ratio)
    {
        const Intrinsics K0 = intrinsicsFromFocalRatio(pair.knownRatio0 > 0.0 ? pair.knownRatio0 : ratio,
            pair.source0.width, pair.source0.height, pair.network0.width, pair.network0.height);
        const Intrinsics K1 = intrinsicsFromFocalRatio(pair.knownRatio1 > 0.0 ? pair.knownRatio1 : ratio,
            pair.source1.width, pair.source1.height, pair.network1.width, pair.network1.height);
        const Mat3 M0 = { K0.fx, 0, K0.cx, 0, K0.fy, K0.cy, 0, 0, 1 };
        const Mat3 M1 = { K1.fx, 0, K1.cx, 0, K1.fy, K1.cy, 0, 0, 1 };

        PoseModel pose;
        if (!poseFromEssential(multiply(transpose(M1), multiply(pair.F, M0)), pose)) return 1e30;

        const Mat3 inverse0 = inverseIntrinsics(K0), inverse1 = inverseIntrinsics(K1);
        refinePose(pose, inverse0, inverse1, pair.matches, refineLossScale, refineInlierThreshold);

        std::vector<double> residuals;
        sampsonResiduals(pose, inverse0, inverse1, pair.matches, residuals);
        return robustCost(residuals, refineLossScale);
    }

    // Returns the shared focal ratio, or 0 when the pairs do not determine it.
    double estimateFocalRatio(std::vector<FocalPair>& pairs)
    {
        // Pairs with many matches that moved a long way say most about the
        // focal length; at most 6 per photo so one view cannot dominate.
        std::sort(pairs.begin(), pairs.end(), [](const FocalPair& a, const FocalPair& b) { return a.score > b.score; });

        std::vector<const FocalPair*> chosen;
        std::map<int, int> used;
        for (const FocalPair& pair : pairs) {
            if (chosen.size() >= 96) break;
            if (used[pair.photo0] >= 6 || used[pair.photo1] >= 6) continue;
            used[pair.photo0]++;
            used[pair.photo1]++;
            chosen.push_back(&pair);
        }
        if (chosen.empty()) return 0.0;

        std::vector<double> ratios(kFocalCandidates);
        for (int i = 0; i < kFocalCandidates; i++) {
            ratios[i] = kMinFocalRatio * std::pow(kMaxFocalRatio / kMinFocalRatio, static_cast<double>(i) / (kFocalCandidates - 1));
        }

        std::vector<double> costs(chosen.size() * kFocalCandidates);
        std::atomic<size_t> next{ 0 };
        std::vector<std::thread> workers;
        for (unsigned k = 0; k < std::max(1u, std::thread::hardware_concurrency() / 2); k++) {
            workers.emplace_back([&] {
                for (size_t job = next++; job < costs.size(); job = next++) {
                    costs[job] = focalCost(*chosen[job / kFocalCandidates], ratios[job % kFocalCandidates]);
                }
            });
        }
        for (std::thread& worker : workers) worker.join();

        // Each pair votes with its cost above its own best, in units of its own
        // noise, and capped so a few false matches cannot decide the result.
        std::vector<double> total(kFocalCandidates, 0.0);
        for (size_t p = 0; p < chosen.size(); p++) {
            const double* cost = &costs[p * kFocalCandidates];
            const double best = *std::min_element(cost, cost + kFocalCandidates);
            const double noise = std::max(best / static_cast<double>(chosen[p]->matches.size()), 1e-4);
            for (int i = 0; i < kFocalCandidates; i++) total[i] += std::min((cost[i] - best) / noise, 50.0);
        }

        const int best = static_cast<int>(std::min_element(total.begin(), total.end()) - total.begin());
        const double contrast = *std::max_element(total.begin(), total.end()) - total[best];

        std::cout << "Focal: tested " << kFocalCandidates << " focal lengths on " << chosen.size() << " pairs:";
        for (int i = 0; i < kFocalCandidates; i += 3) {
            std::cout << "  " << std::lround(ratios[i] * 43.2666) << "mm:" << std::lround(total[i]);
        }
        std::cout << std::endl;

        if (best == 0 || best == kFocalCandidates - 1 || contrast < 10.0) return 0.0;

        // Parabola through the minimum and its neighbours (log focal length)
        const double a = total[best - 1], b = total[best], c = total[best + 1];
        const double curvature = a - 2.0 * b + c;
        const double shift = curvature > 0.0 ? std::clamp(0.5 * (a - c) / curvature, -0.5, 0.5) : 0.0;
        return ratios[best] * std::pow(ratios[1] / ratios[0], shift);
    }

    std::string estimatedFocalPath()
    {
        return (std::filesystem::path(Settings::poseFolder) / "estimated_focal.txt").string();
    }
}


bool loadEstimatedFocal(double& focalRatio)
{
    std::ifstream file(estimatedFocalPath());
    return static_cast<bool>(file >> focalRatio) && focalRatio > 0.0;
}


PoseEstimator::PoseEstimator(const std::string& shaderDirectory)
    : shaderDirectory(shaderDirectory)
{
}


PoseEstimator::~PoseEstimator()
{
    releaseResources();
}


void PoseEstimator::releaseResources()
{
    const GLuint buffers[] = {
        fBuffer, kBuffer, candidateBuffer, scoreBuffer, points0Buffer, points1Buffer,
        indexBuffer, finalRBuffer, finalTBuffer, points3DBuffer,
        outputIndicesBuffer, outputCountBuffer
    };

    for (GLuint buffer : buffers) {
        if (buffer != 0) glDeleteBuffers(1, &buffer);
    }

    fBuffer = 0;
    kBuffer = 0;
    candidateBuffer = 0;
    scoreBuffer = 0;
    points0Buffer = 0;
    points1Buffer = 0;
    indexBuffer = 0;
    finalRBuffer = 0;
    finalTBuffer = 0;
    points3DBuffer = 0;
    outputIndicesBuffer = 0;
    outputCountBuffer = 0;

    essentialShader.reset();
    cheiralityShader.reset();
    selectShader.reset();

    ready = false;
}


GLuint PoseEstimator::makeStorageBuffer(size_t bytes)
{
    GLuint buffer = 0;
    glGenBuffers(1, &buffer);

    if (buffer == 0) return 0;

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER, static_cast<GLsizeiptr>(bytes), nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

    return buffer;
}


bool PoseEstimator::createShaders()
{
    essentialShader = std::make_unique<ComputeShader>(shaderDirectory + "GE_EssentialPose.comp.txt");
    cheiralityShader = std::make_unique<ComputeShader>(shaderDirectory + "GE_Cheirality.comp.txt");
    selectShader = std::make_unique<ComputeShader>(shaderDirectory + "GE_SelectPose.comp.txt");

    return essentialShader->getProgram() != 0
        && cheiralityShader->getProgram() != 0
        && selectShader->getProgram() != 0;
}


bool PoseEstimator::queryUniforms()
{
    cheiralityCount = glGetUniformLocation(cheiralityShader->getProgram(), "uPointCount");
    selectCount = glGetUniformLocation(selectShader->getProgram(), "uPointCount");
    return true;
}


bool PoseEstimator::createBuffers()
{
    fBuffer = makeStorageBuffer(9 * sizeof(float));
    kBuffer = makeStorageBuffer(18 * sizeof(float));
    candidateBuffer = makeStorageBuffer(4 * 12 * sizeof(float));
    scoreBuffer = makeStorageBuffer(4 * sizeof(int));
    points0Buffer = makeStorageBuffer(64);
    points1Buffer = makeStorageBuffer(64);
    indexBuffer = makeStorageBuffer(64);
    finalRBuffer = makeStorageBuffer(9 * sizeof(float));
    finalTBuffer = makeStorageBuffer(3 * sizeof(float));
    points3DBuffer = makeStorageBuffer(64);
    outputIndicesBuffer = makeStorageBuffer(64);
    outputCountBuffer = makeStorageBuffer(sizeof(int));

    return fBuffer != 0 && kBuffer != 0 && candidateBuffer != 0 && scoreBuffer != 0
        && points0Buffer != 0 && points1Buffer != 0 && indexBuffer != 0
        && finalRBuffer != 0 && finalTBuffer != 0 && points3DBuffer != 0
        && outputIndicesBuffer != 0 && outputCountBuffer != 0;
}


bool PoseEstimator::initialize()
{
    releaseResources();

    if (!createShaders()) {
        std::cerr << "PoseEstimator: failed to compile the compute shaders." << std::endl;
        return false;
    }

    queryUniforms();

    if (!createBuffers()) {
        std::cerr << "PoseEstimator: failed to allocate GPU buffers." << std::endl;
        return false;
    }

    ready = true;
    return true;
}


bool PoseEstimator::estimate(const GeometryResult& geometry,
    const SuperPointFeatures& features0,
    const SuperPointFeatures& features1,
    const Intrinsics& intrinsics0,
    const Intrinsics& intrinsics1,
    PoseResult& result)
{
    if (!ready) return false;

    const int count = static_cast<int>(geometry.inliers.size());

    result.image0 = geometry.image0;
    result.image1 = geometry.image1;
    result.totalMatches = geometry.totalMatches;
    result.cheiralityInliers = 0;
    result.points.clear();

    for (int i = 0; i < 9; i++) {
        result.K0[i] = intrinsics0.at(i);
        result.K1[i] = intrinsics1.at(i);
        result.R[i] = 0.0f;
    }
    for (int i = 0; i < 3; i++) result.t[i] = 0.0f;

    if (count < 5 || !intrinsics0.valid() || !intrinsics1.valid()) {
        std::cerr << "PoseEstimator: not enough inliers or invalid intrinsics." << std::endl;
        return false;
    }

    // ---- upload points and their feature indices ----
    std::vector<float> points0;
    std::vector<float> points1;
    std::vector<uint32_t> indices;

    points0.reserve(static_cast<size_t>(count) * 2);
    points1.reserve(static_cast<size_t>(count) * 2);
    indices.reserve(static_cast<size_t>(count) * 2);

    for (const Match& pair : geometry.inliers) {
        if (pair.index0 < 0 || pair.index1 < 0) continue;
        if (static_cast<size_t>(pair.index0) >= features0.count()) continue;
        if (static_cast<size_t>(pair.index1) >= features1.count()) continue;

        const Keypoint& kp0 = features0.keypoints[pair.index0];
        const Keypoint& kp1 = features1.keypoints[pair.index1];

        points0.push_back(kp0.x);
        points0.push_back(kp0.y);
        points1.push_back(kp1.x);
        points1.push_back(kp1.y);
        indices.push_back(static_cast<uint32_t>(pair.index0));
        indices.push_back(static_cast<uint32_t>(pair.index1));
    }

    int pointCount = static_cast<int>(indices.size() / 2);

    if (pointCount < 5) {
        std::cerr << "PoseEstimator: fewer than 5 usable correspondences." << std::endl;
        return false;
    }

    float K[18];
    for (int i = 0; i < 9; i++) {
        K[i] = intrinsics0.at(i);
        K[9 + i] = intrinsics1.at(i);
    }

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, fBuffer);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 9 * sizeof(float), geometry.F);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, kBuffer);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 18 * sizeof(float), K);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, points0Buffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER,
        static_cast<GLsizeiptr>(points0.size() * sizeof(float)), points0.data(), GL_DYNAMIC_DRAW);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, points1Buffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER,
        static_cast<GLsizeiptr>(points1.size() * sizeof(float)), points1.data(), GL_DYNAMIC_DRAW);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, indexBuffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER,
        static_cast<GLsizeiptr>(indices.size() * sizeof(uint32_t)), indices.data(), GL_DYNAMIC_DRAW);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, points3DBuffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER,
        static_cast<GLsizeiptr>(pointCount) * 4 * sizeof(float), nullptr, GL_DYNAMIC_DRAW);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, outputIndicesBuffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER,
        static_cast<GLsizeiptr>(pointCount) * 2 * sizeof(uint32_t), nullptr, GL_DYNAMIC_DRAW);

    // ---- E = K1^T F K0, SVD pose hypotheses ----
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, fBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, kBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, candidateBuffer);

    essentialShader->use();
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // ---- cheirality ----
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, candidateBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, kBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, points0Buffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, points1Buffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, scoreBuffer);

    cheiralityShader->use();
    glUniform1i(cheiralityCount, pointCount);
    glDispatchCompute(4, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // ---- select best pose and triangulate ----
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, candidateBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, scoreBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, kBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, points0Buffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, points1Buffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, finalRBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, finalTBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, points3DBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 8, outputIndicesBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 9, outputCountBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 10, indexBuffer);

    selectShader->use();
    glUniform1i(selectCount, pointCount);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // ---- initial pose (from F + K) ----
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, finalRBuffer);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 9 * sizeof(float), result.R);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, finalTBuffer);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 3 * sizeof(float), result.t);

    // ---- refine R and t on the Sampson error, keep the inliers of the refined pose ----
    {
        std::vector<PixelPair> pixels(static_cast<size_t>(pointCount));
        for (int i = 0; i < pointCount; i++) {
            pixels[i] = { points0[i * 2], points0[i * 2 + 1], points1[i * 2], points1[i * 2 + 1] };
        }

        PoseModel pose;
        for (int i = 0; i < 9; i++) pose.R[i] = result.R[i];
        for (int i = 0; i < 3; i++) pose.t[i] = result.t[i];
        normalize3(pose.t);

        const RefineReport report = refinePose(pose, inverseIntrinsics(intrinsics0), inverseIntrinsics(intrinsics1),
            pixels, refineLossScale, refineInlierThreshold);

        std::vector<double> residuals;
        sampsonResiduals(pose, inverseIntrinsics(intrinsics0), inverseIntrinsics(intrinsics1), pixels, residuals);

        std::vector<float> inlierPoints0;
        std::vector<float> inlierPoints1;
        std::vector<uint32_t> inlierIndices;

        for (int i = 0; i < pointCount; i++) {
            if (std::fabs(residuals[i]) >= refineInlierThreshold) continue;

            inlierPoints0.insert(inlierPoints0.end(), { points0[i * 2], points0[i * 2 + 1] });
            inlierPoints1.insert(inlierPoints1.end(), { points1[i * 2], points1[i * 2 + 1] });
            inlierIndices.insert(inlierIndices.end(), { indices[i * 2], indices[i * 2 + 1] });
        }

        const int inlierCount = static_cast<int>(inlierIndices.size() / 2);

        std::cout << "Pose: refined in " << report.iterations << " iterations, Sampson RMS "
            << report.rmsBefore << " -> " << report.rmsAfter << " px, "
            << inlierCount << " / " << pointCount << " inliers" << std::endl;

        if (inlierCount < 5) {
            std::cerr << "PoseEstimator: too few inliers after refinement." << std::endl;
            return false;
        }

        points0.swap(inlierPoints0);
        points1.swap(inlierPoints1);
        indices.swap(inlierIndices);
        pointCount = inlierCount;

        // [t]x R has four pose interpretations: (R, t), (R, -t) and the
        // "twisted" pair (Rt R, +/-t) with Rt = 2 t t^T - I (180 degrees about
        // t). Refinement may settle on any of them; cheirality picks again.
        Mat3 twist{};
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) twist[r * 3 + c] = 2.0 * pose.t[r] * pose.t[c] - (r == c ? 1.0 : 0.0);
        }
        const Mat3 twistedR = multiply(twist, pose.R);

        float candidates[48];
        for (int c = 0; c < 4; c++) {
            const Mat3& R = (c < 2) ? pose.R : twistedR;
            const double sign = (c % 2 == 0) ? 1.0 : -1.0;

            for (int i = 0; i < 9; i++) candidates[c * 12 + i] = static_cast<float>(R[i]);
            for (int i = 0; i < 3; i++) candidates[c * 12 + 9 + i] = static_cast<float>(sign * pose.t[i]);
        }

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, candidateBuffer);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(candidates), candidates);

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, points0Buffer);
        glBufferData(GL_SHADER_STORAGE_BUFFER,
            static_cast<GLsizeiptr>(points0.size() * sizeof(float)), points0.data(), GL_DYNAMIC_DRAW);

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, points1Buffer);
        glBufferData(GL_SHADER_STORAGE_BUFFER,
            static_cast<GLsizeiptr>(points1.size() * sizeof(float)), points1.data(), GL_DYNAMIC_DRAW);

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, indexBuffer);
        glBufferData(GL_SHADER_STORAGE_BUFFER,
            static_cast<GLsizeiptr>(indices.size() * sizeof(uint32_t)), indices.data(), GL_DYNAMIC_DRAW);

        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);

        // ---- cheirality of the four refined candidates ----
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, candidateBuffer);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, kBuffer);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, points0Buffer);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, points1Buffer);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, scoreBuffer);

        cheiralityShader->use();
        glUniform1i(cheiralityCount, pointCount);
        glDispatchCompute(4, 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // ---- select and triangulate the inliers with the refined pose ----
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, candidateBuffer);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, scoreBuffer);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, kBuffer);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, points0Buffer);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, points1Buffer);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 10, indexBuffer);

        selectShader->use();
        glUniform1i(selectCount, pointCount);
        glDispatchCompute(1, 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }

    // ---- read back ----
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, finalRBuffer);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 9 * sizeof(float), result.R);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, finalTBuffer);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 3 * sizeof(float), result.t);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, outputCountBuffer);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(int), &result.cheiralityInliers);

    result.cheiralityInliers = std::max(0, std::min(result.cheiralityInliers, pointCount));

    std::vector<float> positions(static_cast<size_t>(pointCount) * 4);
    std::vector<uint32_t> pointIndices(static_cast<size_t>(pointCount) * 2);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, points3DBuffer);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0,
        static_cast<GLsizeiptr>(positions.size() * sizeof(float)), positions.data());

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, outputIndicesBuffer);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0,
        static_cast<GLsizeiptr>(pointIndices.size() * sizeof(uint32_t)), pointIndices.data());

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

    result.points.resize(static_cast<size_t>(result.cheiralityInliers));

    for (int i = 0; i < result.cheiralityInliers; i++) {
        ReconstructedPoint& point = result.points[static_cast<size_t>(i)];

        point.x = positions[static_cast<size_t>(i) * 4 + 0];
        point.y = positions[static_cast<size_t>(i) * 4 + 1];
        point.z = positions[static_cast<size_t>(i) * 4 + 2];
        point.index0 = pointIndices[static_cast<size_t>(i) * 2 + 0];
        point.index1 = pointIndices[static_cast<size_t>(i) * 2 + 1];
    }

    std::cout << "Pose: " << result.cheiralityInliers << " / " << pointCount
        << " points in front of both cameras" << std::endl;

    // No candidate put enough points in front of both cameras (degenerate E,
    // wrong intrinsics or a bad F): the pose is meaningless, don't save it.
    if (result.cheiralityInliers < 5) {
        std::cerr << "PoseEstimator: cheirality check failed, pose rejected." << std::endl;
        return false;
    }

    return true;
}


//-----------Binary I/O---------//

bool PoseEstimator::loadGeometry(const std::string& path, GeometryResult& result)
{
    std::ifstream file(path, std::ios::binary);

    if (!file.is_open()) {
        std::cerr << "PoseEstimator: could not open geometry file '" << path << "'" << std::endl;
        return false;
    }

    uint32_t magic = 0, version = 0, name0Length = 0, name1Length = 0;
    uint32_t totalMatches = 0, inlierCount = 0;

    file.read(reinterpret_cast<char*>(&magic), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&version), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&name0Length), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&name1Length), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&totalMatches), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&inlierCount), sizeof(uint32_t));

    if (!file || magic != kGeometryMagic || version != kVersion) {
        std::cerr << "PoseEstimator: invalid geometry file '" << path << "'" << std::endl;
        return false;
    }

    for (int i = 0; i < 9; i++) {
        file.read(reinterpret_cast<char*>(&result.F[i]), sizeof(float));
    }

    result.image0.resize(name0Length);
    result.image1.resize(name1Length);
    file.read(result.image0.data(), static_cast<std::streamsize>(name0Length));
    file.read(result.image1.data(), static_cast<std::streamsize>(name1Length));

    result.totalMatches = static_cast<int>(totalMatches);
    result.inlierCount = static_cast<int>(inlierCount);
    result.inliers.resize(inlierCount);

    for (uint32_t i = 0; i < inlierCount; i++) {
        uint32_t index0 = 0, index1 = 0;
        float score = 0.0f;

        file.read(reinterpret_cast<char*>(&index0), sizeof(uint32_t));
        file.read(reinterpret_cast<char*>(&index1), sizeof(uint32_t));
        file.read(reinterpret_cast<char*>(&score), sizeof(float));

        result.inliers[i].index0 = static_cast<int>(index0);
        result.inliers[i].index1 = static_cast<int>(index1);
        result.inliers[i].score = score;
    }

    if (!file) {
        std::cerr << "PoseEstimator: truncated geometry file '" << path << "'" << std::endl;
        return false;
    }

    return true;
}


bool PoseEstimator::save(const std::string& path, const PoseResult& result)
{
    std::ofstream file(path, std::ios::binary);

    if (!file.is_open()) {
        std::cerr << "PoseEstimator: could not create pose file '" << path << "'" << std::endl;
        return false;
    }

    const uint32_t name0Length = static_cast<uint32_t>(result.image0.size());
    const uint32_t name1Length = static_cast<uint32_t>(result.image1.size());
    const uint32_t totalMatches = static_cast<uint32_t>(result.totalMatches);
    const uint32_t pointCount = static_cast<uint32_t>(result.points.size());

    file.write(reinterpret_cast<const char*>(&kPoseMagic), sizeof(uint32_t));
    file.write(reinterpret_cast<const char*>(&kVersion), sizeof(uint32_t));
    file.write(reinterpret_cast<const char*>(&name0Length), sizeof(uint32_t));
    file.write(reinterpret_cast<const char*>(&name1Length), sizeof(uint32_t));
    file.write(reinterpret_cast<const char*>(&totalMatches), sizeof(uint32_t));
    file.write(reinterpret_cast<const char*>(&pointCount), sizeof(uint32_t));

    for (float value : result.K0) file.write(reinterpret_cast<const char*>(&value), sizeof(float));
    for (float value : result.K1) file.write(reinterpret_cast<const char*>(&value), sizeof(float));
    for (float value : result.R) file.write(reinterpret_cast<const char*>(&value), sizeof(float));
    for (float value : result.t) file.write(reinterpret_cast<const char*>(&value), sizeof(float));

    file.write(result.image0.data(), static_cast<std::streamsize>(result.image0.size()));
    file.write(result.image1.data(), static_cast<std::streamsize>(result.image1.size()));

    for (const ReconstructedPoint& point : result.points) {
        file.write(reinterpret_cast<const char*>(&point.x), sizeof(float));
        file.write(reinterpret_cast<const char*>(&point.y), sizeof(float));
        file.write(reinterpret_cast<const char*>(&point.z), sizeof(float));
        file.write(reinterpret_cast<const char*>(&point.index0), sizeof(uint32_t));
        file.write(reinterpret_cast<const char*>(&point.index1), sizeof(uint32_t));
    }

    file.close();
    return static_cast<bool>(file);
}


bool PoseEstimator::load(const std::string& path, PoseResult& result)
{
    std::ifstream file(path, std::ios::binary);

    if (!file.is_open()) {
        std::cerr << "PoseEstimator: could not open pose file '" << path << "'" << std::endl;
        return false;
    }

    uint32_t magic = 0, version = 0, name0Length = 0, name1Length = 0;
    uint32_t totalMatches = 0, pointCount = 0;

    file.read(reinterpret_cast<char*>(&magic), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&version), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&name0Length), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&name1Length), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&totalMatches), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&pointCount), sizeof(uint32_t));

    if (!file || magic != kPoseMagic || version != kVersion) {
        std::cerr << "PoseEstimator: invalid pose file '" << path << "'" << std::endl;
        return false;
    }

    file.read(reinterpret_cast<char*>(result.K0), sizeof(result.K0));
    file.read(reinterpret_cast<char*>(result.K1), sizeof(result.K1));
    file.read(reinterpret_cast<char*>(result.R), sizeof(result.R));
    file.read(reinterpret_cast<char*>(result.t), sizeof(result.t));

    result.image0.resize(name0Length);
    result.image1.resize(name1Length);
    file.read(result.image0.data(), static_cast<std::streamsize>(name0Length));
    file.read(result.image1.data(), static_cast<std::streamsize>(name1Length));

    result.totalMatches = static_cast<int>(totalMatches);
    result.cheiralityInliers = static_cast<int>(pointCount);
    result.points.resize(pointCount);

    for (ReconstructedPoint& point : result.points) {
        file.read(reinterpret_cast<char*>(&point.x), sizeof(float));
        file.read(reinterpret_cast<char*>(&point.y), sizeof(float));
        file.read(reinterpret_cast<char*>(&point.z), sizeof(float));
        file.read(reinterpret_cast<char*>(&point.index0), sizeof(uint32_t));
        file.read(reinterpret_cast<char*>(&point.index1), sizeof(uint32_t));
    }

    if (!file) {
        std::cerr << "PoseEstimator: truncated pose file '" << path << "'" << std::endl;
        return false;
    }

    return true;
}


//-----------Mode---------//

bool runPoseMode(double estimatedRatio)
{
    std::cout << "\n=============== Camera Pose Mode ===============" << std::endl;

    namespace fs = std::filesystem;

    if (!Function::createDirectory(Settings::poseFolder)) return false;

    if (!fs::exists(Settings::geometryFolder)) {
        std::cout << "ERROR: run Geometry Verification first (missing geometry folder)." << std::endl;
        return false;
    }

    PoseEstimator estimator;

    if (!estimator.initialize()) {
        std::cout << "ERROR: PoseEstimator failed to initialize!" << std::endl;
        return false;
    }


    // ---------Load the verified pairs and their photos---------
    struct Photo
    {
        int index = -1;
        ImageSize source;
        ImageSize network;
        double focalRatio = 0.0;    // focal length / diagonal, 0 = unknown
        SuperPointFeatures features;
        bool ok = false;
    };

    struct Pair
    {
        std::string base;
        GeometryResult geometry;
    };

    constexpr const char* suffix = "_fundamental.bin";
    std::vector<Pair> pairs;
    std::map<std::string, Photo> photos;

    for (const auto& entry : fs::directory_iterator(Settings::geometryFolder)) {
        const std::string fileName = entry.path().filename().string();

        if (!entry.is_regular_file() || fileName.size() <= std::strlen(suffix) ||
            fileName.compare(fileName.size() - std::strlen(suffix), std::strlen(suffix), suffix) != 0) {
            continue;
        }

        Pair pair;
        if (!PoseEstimator::loadGeometry(entry.path().string(), pair.geometry)) continue;
        pair.base = fileName.substr(0, fileName.size() - std::strlen(suffix));
        photos[pair.geometry.image0];
        photos[pair.geometry.image1];
        pairs.push_back(std::move(pair));
    }

    int known = 0, unknown = 0;

    for (auto& [name, photo] : photos) {
        photo.index = known + unknown;
        const std::string path = findImagePath(name);
        int channels = 0;

        if (path.empty() || !stbi_info(path.c_str(), &photo.source.width, &photo.source.height, &channels)) {
            std::cout << "Pose: photo '" << name << "' not found or unreadable, skipping it." << std::endl;
            continue;
        }

        const std::string featurePath = (fs::path(Settings::featureFolder) / (name + "_superpoint.bin")).string();
        if (!Geometry::loadFeatures(featurePath, photo.features)) {
            std::cout << "Pose: no features for '" << name << "', skipping it." << std::endl;
            continue;
        }

        photo.network = Function::computeNetworkSize(photo.source, Settings::maxLongSide);
        photo.focalRatio = Settings::focal35 > 0.0 ? Settings::focal35 / 43.2666
            : focalRatioFromExif(path, photo.source.width, photo.source.height);
        photo.ok = true;
        photo.focalRatio > 0.0 ? known++ : unknown++;
    }


    // ---------Focal length of the photos without EXIF---------
    std::error_code ignored;
    fs::remove(estimatedFocalPath(), ignored);

    std::cout << "Focal length: known for " << known << " photos, to be estimated for " << unknown << std::endl;

    if (unknown > 0) {
        double ratio = estimatedRatio;

        if (ratio <= 0.0) {
            std::vector<FocalPair> focalPairs;

            for (const Pair& pair : pairs) {
                const Photo& p0 = photos[pair.geometry.image0];
                const Photo& p1 = photos[pair.geometry.image1];
                if (!p0.ok || !p1.ok || pair.geometry.inliers.size() < 40) continue;
                if (p0.focalRatio > 0.0 && p1.focalRatio > 0.0) continue;

                FocalPair fp;
                for (int i = 0; i < 9; i++) fp.F[i] = pair.geometry.F[i];
                fp.source0 = p0.source; fp.network0 = p0.network; fp.knownRatio0 = p0.focalRatio; fp.photo0 = p0.index;
                fp.source1 = p1.source; fp.network1 = p1.network; fp.knownRatio1 = p1.focalRatio; fp.photo1 = p1.index;

                double motion = 0.0;
                const size_t step = std::max<size_t>(1, pair.geometry.inliers.size() / 250);
                for (size_t i = 0; i < pair.geometry.inliers.size(); i += step) {
                    const Match& match = pair.geometry.inliers[i];
                    if (match.index0 >= p0.features.count() || match.index1 >= p1.features.count()) continue;
                    const Keypoint& a = p0.features.keypoints[match.index0];
                    const Keypoint& b = p1.features.keypoints[match.index1];
                    fp.matches.push_back({ a.x, a.y, b.x, b.y });
                    motion += std::hypot(a.x - b.x, a.y - b.y);
                }
                if (fp.matches.size() < 20) continue;
                fp.score = motion / std::hypot(p0.network.width, p0.network.height);
                focalPairs.push_back(std::move(fp));
            }

            ratio = estimateFocalRatio(focalPairs);

            if (ratio > 0.0) {
                std::cout << "Focal: estimated from the photos: " << ratio * 43.2666 << " mm (35 mm equivalent)" << std::endl;
            } else {
                ratio = kFallbackFocalRatio;
                std::cout << "Focal: the photos do not determine it; starting from " << ratio * 43.2666
                    << " mm (a phone's main camera). Pass --focal35 <mm> if you know it." << std::endl;
            }
        } else {
            std::cout << "Focal: using the refined estimate, " << ratio * 43.2666 << " mm (35 mm equivalent)" << std::endl;
        }

        for (auto& [name, photo] : photos) {
            if (photo.ok && photo.focalRatio <= 0.0) photo.focalRatio = ratio;
        }

        // Tells the sparse reconstruction to refine the focal length. Only when
        // no photo has a known one: the refinement scales every camera together.
        if (known == 0) std::ofstream(estimatedFocalPath()) << std::setprecision(10) << ratio << std::endl;
    }


    // ---------Pose of every pair---------
    int processed = 0;

    for (const Pair& pair : pairs) {
        const Photo& photo0 = photos[pair.geometry.image0];
        const Photo& photo1 = photos[pair.geometry.image1];
        const std::string outputPath = (fs::path(Settings::poseFolder) / (pair.base + "_pose.bin")).string();

        std::cout << "\nPose: '" << pair.geometry.image0 << "' <-> '" << pair.geometry.image1 << "'" << std::endl;

        PoseResult result;

        if (!photo0.ok || !photo1.ok || !estimator.estimate(pair.geometry, photo0.features, photo1.features,
            intrinsicsFromFocalRatio(photo0.focalRatio, photo0.source.width, photo0.source.height, photo0.network.width, photo0.network.height),
            intrinsicsFromFocalRatio(photo1.focalRatio, photo1.source.width, photo1.source.height, photo1.network.width, photo1.network.height),
            result)) {
            // Don't leave a pose from an earlier run for the next stages to read.
            fs::remove(outputPath, ignored);
            continue;
        }

        if (PoseEstimator::save(outputPath, result)) {
            std::cout << "Pose file saved: " << outputPath << std::endl;
        } else {
            std::cout << "ERROR: Failed while writing pose file!" << std::endl;
        }

        processed++;
    }

    std::cout << "\nPose summary: " << processed << " pairs reconstructed" << std::endl;
    std::cout << "=================================" << std::endl;

    return processed > 0;
}
