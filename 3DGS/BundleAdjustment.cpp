#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "BundleAdjustment.h"

#include "Function.h"
#include "Geometry.h"
#include "Settings.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>


namespace
{
    constexpr uint32_t kSparseMagic = 0x53505253;   // "SPRS"
    constexpr uint32_t kVersion = 1;

    // An observation whose point is this close to (or behind) the camera
    // plane gets no Jacobian and a capped residual.
    constexpr double kMinDepth = 1e-9;
    constexpr double kBehindResidual = 1e3;


    //-----------Problem in double precision---------//

    struct Camera
    {
        double R[9];
        double t[3];
        double fx, fy, cx, cy;   // EXIF intrinsics; the shared factor k multiplies fx and fy
    };

    struct Observation
    {
        int camera;
        int point;
        double x, y;             // keypoint, network pixels
    };

    struct Problem
    {
        std::vector<Camera> cameras;
        std::vector<std::array<double, 3>> points;
        std::vector<Observation> observations;
        double focal = 1.0;

        // Index of every camera parameter in the reduced system, -1 = held fixed.
        // Order: rotation (3), translation (3).
        std::vector<std::array<int, 6>> parameter;
        int focalParameter = -1;
        int size = 0;

        std::vector<std::vector<int>> observationsOfPoint;
    };


    //-----------Small helpers---------//

    void rotationFromVector(const double w[3], double R[9])
    {
        const double theta = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
        const double K[9] = { 0.0, -w[2], w[1], w[2], 0.0, -w[0], -w[1], w[0], 0.0 };

        double K2[9];
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                K2[r * 3 + c] = K[r * 3 + 0] * K[0 * 3 + c] + K[r * 3 + 1] * K[1 * 3 + c] + K[r * 3 + 2] * K[2 * 3 + c];
            }
        }

        const double a = theta < 1e-8 ? 1.0 - theta * theta / 6.0 : std::sin(theta) / theta;
        const double b = theta < 1e-8 ? 0.5 - theta * theta / 24.0 : (1.0 - std::cos(theta)) / (theta * theta);

        for (int i = 0; i < 9; i++) R[i] = (i % 4 == 0 ? 1.0 : 0.0) + a * K[i] + b * K2[i];
    }

    void multiply3(const double a[9], const double b[9], double out[9])
    {
        double result[9];
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                result[r * 3 + c] = a[r * 3 + 0] * b[0 * 3 + c] + a[r * 3 + 1] * b[1 * 3 + c] + a[r * 3 + 2] * b[2 * 3 + c];
            }
        }
        std::memcpy(out, result, sizeof(result));
    }

    // Inverse of a symmetric 3x3 matrix; false when singular.
    bool inverse3(const double m[9], double out[9])
    {
        const double c00 = m[4] * m[8] - m[5] * m[7];
        const double c01 = m[5] * m[6] - m[3] * m[8];
        const double c02 = m[3] * m[7] - m[4] * m[6];
        const double det = m[0] * c00 + m[1] * c01 + m[2] * c02;

        if (!(std::fabs(det) > 1e-300)) return false;

        const double inv = 1.0 / det;
        out[0] = c00 * inv;
        out[1] = (m[2] * m[7] - m[1] * m[8]) * inv;
        out[2] = (m[1] * m[5] - m[2] * m[4]) * inv;
        out[3] = c01 * inv;
        out[4] = (m[0] * m[8] - m[2] * m[6]) * inv;
        out[5] = (m[2] * m[3] - m[0] * m[5]) * inv;
        out[6] = c02 * inv;
        out[7] = (m[1] * m[6] - m[0] * m[7]) * inv;
        out[8] = (m[0] * m[4] - m[1] * m[3]) * inv;
        return true;
    }

    // Dense Cholesky solve of A x = b (A symmetric positive definite, n x n,
    // row-major, overwritten). Returns false if A is not positive definite.
    bool choleskySolve(std::vector<double>& A, std::vector<double>& b, int n)
    {
        for (int j = 0; j < n; j++) {
            double* rowJ = &A[static_cast<size_t>(j) * n];

            double diagonal = rowJ[j];
            for (int k = 0; k < j; k++) diagonal -= rowJ[k] * rowJ[k];
            if (!(diagonal > 0.0)) return false;

            const double ljj = std::sqrt(diagonal);
            rowJ[j] = ljj;

            for (int i = j + 1; i < n; i++) {
                double* rowI = &A[static_cast<size_t>(i) * n];
                double value = rowI[j];
                for (int k = 0; k < j; k++) value -= rowI[k] * rowJ[k];
                rowI[j] = value / ljj;
            }
        }

        // L y = b
        for (int i = 0; i < n; i++) {
            const double* rowI = &A[static_cast<size_t>(i) * n];
            double value = b[i];
            for (int k = 0; k < i; k++) value -= rowI[k] * b[k];
            b[i] = value / rowI[i];
        }

        // L^T x = y
        for (int i = n - 1; i >= 0; i--) {
            double value = b[i];
            for (int k = i + 1; k < n; k++) value -= A[static_cast<size_t>(k) * n + i] * b[k];
            b[i] = value / A[static_cast<size_t>(i) * n + i];
        }

        return true;
    }


    //-----------Residual and Jacobian of one observation---------//

    struct Linearization
    {
        double r[2];
        double Jc[2][7];   // rotation (3), translation (3), focal factor (1)
        double Jp[2][3];
        bool valid;        // false: point at or behind the camera, no Jacobian
    };

    void residual(const Problem& problem, const Observation& o, double r[2], bool& valid)
    {
        const Camera& c = problem.cameras[o.camera];
        const auto& X = problem.points[o.point];

        double Xc[3];
        for (int i = 0; i < 3; i++) {
            Xc[i] = c.R[i * 3 + 0] * X[0] + c.R[i * 3 + 1] * X[1] + c.R[i * 3 + 2] * X[2] + c.t[i];
        }

        if (Xc[2] <= kMinDepth) {
            r[0] = r[1] = kBehindResidual;
            valid = false;
            return;
        }

        r[0] = problem.focal * c.fx * Xc[0] / Xc[2] + c.cx - o.x;
        r[1] = problem.focal * c.fy * Xc[1] / Xc[2] + c.cy - o.y;
        valid = true;
    }

    void linearize(const Problem& problem, const Observation& o, Linearization& L)
    {
        const Camera& c = problem.cameras[o.camera];
        const auto& X = problem.points[o.point];

        double a[3];    // R X
        for (int i = 0; i < 3; i++) a[i] = c.R[i * 3 + 0] * X[0] + c.R[i * 3 + 1] * X[1] + c.R[i * 3 + 2] * X[2];
        const double Xc[3] = { a[0] + c.t[0], a[1] + c.t[1], a[2] + c.t[2] };

        std::memset(&L, 0, sizeof(L));

        if (Xc[2] <= kMinDepth) {
            L.r[0] = L.r[1] = kBehindResidual;
            L.valid = false;
            return;
        }

        const double z = Xc[2];
        const double fx = problem.focal * c.fx;
        const double fy = problem.focal * c.fy;

        L.r[0] = fx * Xc[0] / z + c.cx - o.x;
        L.r[1] = fy * Xc[1] / z + c.cy - o.y;
        L.valid = true;

        // d(u, v) / d Xc
        const double D[2][3] = {
            { fx / z, 0.0, -fx * Xc[0] / (z * z) },
            { 0.0, fy / z, -fy * Xc[1] / (z * z) }
        };

        // d Xc / d w for R <- exp(w) R:  -[R X]x
        const double S[3][3] = {
            {  0.0,   a[2], -a[1] },
            { -a[2],  0.0,   a[0] },
            {  a[1], -a[0],  0.0  }
        };

        for (int row = 0; row < 2; row++) {
            for (int k = 0; k < 3; k++) {
                L.Jc[row][k] = D[row][0] * S[0][k] + D[row][1] * S[1][k] + D[row][2] * S[2][k];   // rotation
                L.Jc[row][3 + k] = D[row][k];                                                        // translation
                L.Jp[row][k] = D[row][0] * c.R[0 * 3 + k] + D[row][1] * c.R[1 * 3 + k] + D[row][2] * c.R[2 * 3 + k];
            }
        }

        L.Jc[0][6] = c.fx * Xc[0] / z;   // d u / d focal factor
        L.Jc[1][6] = c.fy * Xc[1] / z;
    }

    double cauchy(double squared, double c)
    {
        return 0.5 * c * c * std::log1p(squared / (c * c));
    }

    double totalCost(const Problem& problem, double lossScale)
    {
        double cost = 0.0;
        for (const Observation& o : problem.observations) {
            double r[2];
            bool valid = false;
            residual(problem, o, r, valid);
            cost += cauchy(r[0] * r[0] + r[1] * r[1], lossScale);
        }
        return cost;
    }

    void errorStatistics(const Problem& problem, double& rms, double& median)
    {
        std::vector<double> errors;
        errors.reserve(problem.observations.size());

        double sum = 0.0;
        for (const Observation& o : problem.observations) {
            double r[2];
            bool valid = false;
            residual(problem, o, r, valid);
            const double squared = r[0] * r[0] + r[1] * r[1];
            sum += squared;
            errors.push_back(std::sqrt(squared));
        }

        rms = errors.empty() ? 0.0 : std::sqrt(sum / static_cast<double>(errors.size()));

        if (errors.empty()) {
            median = 0.0;
        } else {
            std::nth_element(errors.begin(), errors.begin() + static_cast<std::ptrdiff_t>(errors.size() / 2), errors.end());
            median = errors[errors.size() / 2];
        }
    }


    //-----------One Levenberg-Marquardt step---------//

    // Builds the damped, Schur-reduced system, solves it and writes the
    // updated parameters into `next`. Returns false if the system could not
    // be solved (then the caller raises the damping).
    bool computeStep(const Problem& problem, double lambda, double lossScale, Problem& next)
    {
        const int n = problem.size;
        const size_t pointCount = problem.points.size();

        std::vector<double> S(static_cast<size_t>(n) * n, 0.0);
        std::vector<double> g(static_cast<size_t>(n), 0.0);
        std::vector<double> diagonal(static_cast<size_t>(n), 0.0);   // of the camera block before reduction

        // Kept per point for the back-substitution.
        struct PointBlock
        {
            double Hinv[9];
            double gp[3];
            std::vector<std::array<double, 21>> W;   // Jc^T w Jp, 7 x 3 per observation
            std::vector<std::array<int, 7>> index;
        };

        std::vector<PointBlock> blocks(pointCount);

        for (size_t p = 0; p < pointCount; p++) {
            PointBlock& block = blocks[p];
            double Hpp[9] = {};
            std::memset(block.gp, 0, sizeof(block.gp));

            for (int oi : problem.observationsOfPoint[p]) {
                const Observation& o = problem.observations[oi];

                Linearization L;
                linearize(problem, o, L);
                if (!L.valid) continue;

                const double squared = L.r[0] * L.r[0] + L.r[1] * L.r[1];
                const double w = 1.0 / (1.0 + squared / (lossScale * lossScale));

                std::array<int, 7> index;
                for (int k = 0; k < 6; k++) index[k] = problem.parameter[o.camera][k];
                index[6] = problem.focalParameter;

                // Camera-camera block and gradient
                for (int a = 0; a < 7; a++) {
                    if (index[a] < 0) continue;
                    g[index[a]] += w * (L.Jc[0][a] * L.r[0] + L.Jc[1][a] * L.r[1]);
                    diagonal[index[a]] += w * (L.Jc[0][a] * L.Jc[0][a] + L.Jc[1][a] * L.Jc[1][a]);

                    for (int b = 0; b < 7; b++) {
                        if (index[b] < 0) continue;
                        S[static_cast<size_t>(index[a]) * n + index[b]] +=
                            w * (L.Jc[0][a] * L.Jc[0][b] + L.Jc[1][a] * L.Jc[1][b]);
                    }
                }

                // Point block, gradient and the camera-point coupling
                std::array<double, 21> W;
                for (int a = 0; a < 3; a++) {
                    block.gp[a] += w * (L.Jp[0][a] * L.r[0] + L.Jp[1][a] * L.r[1]);
                    for (int b = 0; b < 3; b++) {
                        Hpp[a * 3 + b] += w * (L.Jp[0][a] * L.Jp[0][b] + L.Jp[1][a] * L.Jp[1][b]);
                    }
                }
                for (int a = 0; a < 7; a++) {
                    for (int b = 0; b < 3; b++) {
                        W[a * 3 + b] = w * (L.Jc[0][a] * L.Jp[0][b] + L.Jc[1][a] * L.Jp[1][b]);
                    }
                }

                block.W.push_back(W);
                block.index.push_back(index);
            }

            // Damping of the point block
            for (int i = 0; i < 3; i++) Hpp[i * 4] += lambda * std::max(Hpp[i * 4], 1e-9);

            if (block.W.empty() || !inverse3(Hpp, block.Hinv)) {
                std::memset(block.Hinv, 0, sizeof(block.Hinv));
                block.W.clear();
                block.index.clear();
                continue;
            }

            // Schur complement: S -= W Hinv W^T, g -= W Hinv gp
            const size_t m = block.W.size();
            std::vector<std::array<double, 21>> WH(m);   // W Hinv, 7 x 3

            for (size_t i = 0; i < m; i++) {
                for (int a = 0; a < 7; a++) {
                    for (int b = 0; b < 3; b++) {
                        WH[i][a * 3 + b] = block.W[i][a * 3 + 0] * block.Hinv[0 * 3 + b]
                                         + block.W[i][a * 3 + 1] * block.Hinv[1 * 3 + b]
                                         + block.W[i][a * 3 + 2] * block.Hinv[2 * 3 + b];
                    }
                }
            }

            for (size_t i = 0; i < m; i++) {
                for (int a = 0; a < 7; a++) {
                    const int ia = block.index[i][a];
                    if (ia < 0) continue;

                    g[ia] -= WH[i][a * 3 + 0] * block.gp[0] + WH[i][a * 3 + 1] * block.gp[1] + WH[i][a * 3 + 2] * block.gp[2];

                    for (size_t j = 0; j < m; j++) {
                        for (int b = 0; b < 7; b++) {
                            const int jb = block.index[j][b];
                            if (jb < 0) continue;

                            S[static_cast<size_t>(ia) * n + jb] -=
                                WH[i][a * 3 + 0] * block.W[j][b * 3 + 0]
                              + WH[i][a * 3 + 1] * block.W[j][b * 3 + 1]
                              + WH[i][a * 3 + 2] * block.W[j][b * 3 + 2];
                        }
                    }
                }
            }
        }

        // Damping of the camera block (Marquardt: scaled by the diagonal of the
        // camera Hessian before the reduction; adding it after is equivalent).
        for (int i = 0; i < n; i++) {
            S[static_cast<size_t>(i) * n + i] += lambda * std::max(diagonal[i], 1e-9);
        }

        // ---- solve S dc = -g ----
        std::vector<double> dc(g.size());
        for (size_t i = 0; i < g.size(); i++) dc[i] = -g[i];

        if (n > 0 && !choleskySolve(S, dc, n)) return false;

        // ---- apply ----
        next = problem;

        for (size_t c = 0; c < problem.cameras.size(); c++) {
            const auto& index = problem.parameter[c];
            double w[3] = {};
            bool any = false;

            for (int k = 0; k < 3; k++) {
                if (index[k] >= 0) { w[k] = dc[index[k]]; any = true; }
                if (index[3 + k] >= 0) next.cameras[c].t[k] += dc[index[3 + k]];
            }

            if (any) {
                double dR[9];
                rotationFromVector(w, dR);
                multiply3(dR, problem.cameras[c].R, next.cameras[c].R);
            }
        }

        if (problem.focalParameter >= 0) next.focal += dc[problem.focalParameter];

        // Points: dp = Hinv (-gp - W^T dc)
        for (size_t p = 0; p < pointCount; p++) {
            const PointBlock& block = blocks[p];
            if (block.W.empty()) continue;

            double rhs[3] = { -block.gp[0], -block.gp[1], -block.gp[2] };

            for (size_t i = 0; i < block.W.size(); i++) {
                for (int a = 0; a < 7; a++) {
                    const int ia = block.index[i][a];
                    if (ia < 0) continue;
                    for (int b = 0; b < 3; b++) rhs[b] -= block.W[i][a * 3 + b] * dc[ia];
                }
            }

            for (int b = 0; b < 3; b++) {
                next.points[p][b] += block.Hinv[b * 3 + 0] * rhs[0] + block.Hinv[b * 3 + 1] * rhs[1] + block.Hinv[b * 3 + 2] * rhs[2];
            }
        }

        return true;
    }


    // Levenberg-Marquardt until the cost stops improving.
    int optimize(Problem& problem, const BundleAdjustmentConfig& config)
    {
        double cost = totalCost(problem, config.lossScale);
        double lambda = 1e-4;
        int iterations = 0;

        Problem candidate;

        for (int iteration = 0; iteration < config.maxIterations; iteration++) {
            iterations++;
            bool improved = false;
            double relative = 0.0;

            for (int attempt = 0; attempt < 10 && !improved; attempt++) {
                if (!computeStep(problem, lambda, config.lossScale, candidate)) {
                    lambda *= 10.0;
                    continue;
                }

                const double candidateCost = totalCost(candidate, config.lossScale);

                if (candidateCost < cost) {
                    relative = (cost - candidateCost) / std::max(cost, 1e-30);
                    problem = std::move(candidate);
                    cost = candidateCost;
                    lambda = std::max(lambda / 3.0, 1e-12);
                    improved = true;
                } else {
                    lambda *= 5.0;
                }
            }

            if (config.verbose) {
                double rms = 0.0, median = 0.0;
                errorStatistics(problem, rms, median);
                std::cout << "  iteration " << iteration + 1 << ": robust cost " << cost
                    << ", RMS " << rms << " px, median " << median << " px, focal x" << problem.focal
                    << (improved ? "" : " (no improvement)") << std::endl;
            }

            if (!improved || relative < 1e-8) break;
        }

        return iterations;
    }


    // Removes observations above the threshold (or behind their camera), then
    // points with fewer than two observations. Rebuilds observationsOfPoint.
    void removeOutliers(Problem& problem, double threshold, size_t& removedObservations,
        std::vector<char>& pointAlive)
    {
        std::vector<Observation> kept;
        kept.reserve(problem.observations.size());

        for (const Observation& o : problem.observations) {
            if (!pointAlive[o.point]) continue;

            double r[2];
            bool valid = false;
            residual(problem, o, r, valid);

            if (valid && std::sqrt(r[0] * r[0] + r[1] * r[1]) <= threshold) {
                kept.push_back(o);
            } else {
                removedObservations++;
            }
        }

        std::vector<int> count(problem.points.size(), 0);
        for (const Observation& o : kept) count[o.point]++;

        problem.observations.clear();
        for (const Observation& o : kept) {
            if (count[o.point] >= 2) problem.observations.push_back(o);
        }

        for (size_t p = 0; p < problem.points.size(); p++) {
            if (count[p] < 2) pointAlive[p] = 0;
        }

        problem.observationsOfPoint.assign(problem.points.size(), {});
        for (int i = 0; i < static_cast<int>(problem.observations.size()); i++) {
            problem.observationsOfPoint[problem.observations[i].point].push_back(i);
        }
    }
}


//-----------Public API---------//

bool bundleAdjust(SparseModel& model, const std::vector<SuperPointFeatures>& features,
    const BundleAdjustmentConfig& config, BundleAdjustmentReport& report)
{
    report = BundleAdjustmentReport();

    Problem problem;

    // ---- cameras ----
    problem.cameras.resize(model.cameras.size());
    for (size_t c = 0; c < model.cameras.size(); c++) {
        const SparseCamera& in = model.cameras[c];
        Camera& out = problem.cameras[c];
        for (int i = 0; i < 9; i++) out.R[i] = in.R[i];
        for (int i = 0; i < 3; i++) out.t[i] = in.t[i];
        out.fx = in.fx;
        out.fy = in.fy;
        out.cx = in.cx;
        out.cy = in.cy;
    }

    // ---- points and observations ----
    problem.points.resize(model.points.size());
    std::vector<char> usedCamera(model.cameras.size(), 0);

    for (size_t p = 0; p < model.points.size(); p++) {
        const SparsePoint& point = model.points[p];
        problem.points[p] = { point.x, point.y, point.z };

        for (const TrackObservation& observation : point.observations) {
            if (observation.camera >= model.cameras.size()) continue;
            if (!model.cameras[observation.camera].registered) continue;
            if (observation.feature >= features[observation.camera].count()) continue;

            const Keypoint& kp = features[observation.camera].keypoints[observation.feature];
            problem.observations.push_back({ static_cast<int>(observation.camera), static_cast<int>(p), kp.x, kp.y });
            usedCamera[observation.camera] = 1;
        }
    }

    if (problem.observations.empty()) {
        std::cerr << "BundleAdjustment: no observations." << std::endl;
        return false;
    }

    // ---- gauge: first used camera fixed, scale fixed on the farthest camera ----
    int anchor = -1;
    for (size_t c = 0; c < model.cameras.size(); c++) {
        if (usedCamera[c]) { anchor = static_cast<int>(c); break; }
    }

    auto centre = [&](int c, double out[3]) {
        const Camera& camera = problem.cameras[c];
        for (int i = 0; i < 3; i++) {
            out[i] = -(camera.R[0 * 3 + i] * camera.t[0] + camera.R[1 * 3 + i] * camera.t[1] + camera.R[2 * 3 + i] * camera.t[2]);
        }
    };

    double anchorCentre[3];
    centre(anchor, anchorCentre);

    int scaleCamera = -1;
    double farthest = 0.0;
    for (size_t c = 0; c < model.cameras.size(); c++) {
        if (!usedCamera[c] || static_cast<int>(c) == anchor) continue;
        double C[3];
        centre(static_cast<int>(c), C);
        const double d = std::hypot(C[0] - anchorCentre[0], C[1] - anchorCentre[1], C[2] - anchorCentre[2]);
        if (d > farthest) { farthest = d; scaleCamera = static_cast<int>(c); }
    }

    int scaleComponent = 0;
    if (scaleCamera >= 0) {
        const double* t = problem.cameras[scaleCamera].t;
        for (int i = 1; i < 3; i++) {
            if (std::fabs(t[i]) > std::fabs(t[scaleComponent])) scaleComponent = i;
        }
    }

    problem.parameter.assign(model.cameras.size(), { -1, -1, -1, -1, -1, -1 });
    int next = 0;
    for (size_t c = 0; c < model.cameras.size(); c++) {
        if (!usedCamera[c] || static_cast<int>(c) == anchor) continue;
        for (int k = 0; k < 6; k++) {
            if (static_cast<int>(c) == scaleCamera && k == 3 + scaleComponent) continue;
            problem.parameter[c][k] = next++;
        }
    }
    if (config.refineFocal) problem.focalParameter = next++;
    problem.size = next;

    problem.observationsOfPoint.assign(problem.points.size(), {});
    for (int i = 0; i < static_cast<int>(problem.observations.size()); i++) {
        problem.observationsOfPoint[problem.observations[i].point].push_back(i);
    }

    int cameraCount = 0;
    for (char used : usedCamera) cameraCount += used ? 1 : 0;

    double median = 0.0;
    errorStatistics(problem, report.rmsBefore, median);

    if (config.verbose) {
        std::cout << "BundleAdjustment: " << cameraCount << " cameras, " << problem.points.size() << " points, "
            << problem.observations.size() << " observations, " << problem.size << " camera parameters" << std::endl;
        std::cout << "BundleAdjustment: fixed '" << model.cameras[anchor].name << "' (origin)";
        if (scaleCamera >= 0) {
            std::cout << " and t" << "xyz"[scaleComponent] << " of '" << model.cameras[scaleCamera].name << "' (scale)";
        }
        std::cout << std::endl;
        std::cout << "BundleAdjustment: input RMS " << report.rmsBefore << " px, median " << median << " px" << std::endl;
    }

    // ---- rounds of optimisation + outlier removal ----
    std::vector<char> pointAlive(problem.points.size(), 1);

    for (int round = 0; round < std::max(1, config.rounds); round++) {
        if (config.verbose) std::cout << "BundleAdjustment: round " << round + 1 << std::endl;

        report.iterations += optimize(problem, config);

        const size_t before = problem.observations.size();
        removeOutliers(problem, config.outlierThreshold, report.removedObservations, pointAlive);

        if (config.verbose) {
            std::cout << "BundleAdjustment: removed " << before - problem.observations.size()
                << " observations above " << config.outlierThreshold << " px" << std::endl;
        }

        if (before == problem.observations.size() && round > 0) break;
    }

    errorStatistics(problem, report.rmsAfter, report.medianAfter);
    report.focalScale = problem.focal;

    // ---- write back ----
    for (size_t c = 0; c < model.cameras.size(); c++) {
        SparseCamera& out = model.cameras[c];
        const Camera& in = problem.cameras[c];
        for (int i = 0; i < 9; i++) out.R[i] = static_cast<float>(in.R[i]);
        for (int i = 0; i < 3; i++) out.t[i] = static_cast<float>(in.t[i]);
        out.fx = static_cast<float>(in.fx * problem.focal);
        out.fy = static_cast<float>(in.fy * problem.focal);
        if (!usedCamera[c]) out.registered = false;
    }

    std::vector<SparsePoint> points;
    points.reserve(model.points.size());

    std::vector<std::vector<int>> observationsOfPoint(problem.points.size());
    for (int i = 0; i < static_cast<int>(problem.observations.size()); i++) {
        observationsOfPoint[problem.observations[i].point].push_back(i);
    }

    for (size_t p = 0; p < problem.points.size(); p++) {
        if (!pointAlive[p] || observationsOfPoint[p].size() < 2) {
            report.removedPoints++;
            continue;
        }

        SparsePoint point = model.points[p];
        point.x = static_cast<float>(problem.points[p][0]);
        point.y = static_cast<float>(problem.points[p][1]);
        point.z = static_cast<float>(problem.points[p][2]);
        point.observations.clear();

        double errorSum = 0.0;
        for (int oi : observationsOfPoint[p]) {
            const Observation& o = problem.observations[oi];
            double r[2];
            bool valid = false;
            residual(problem, o, r, valid);
            errorSum += std::sqrt(r[0] * r[0] + r[1] * r[1]);

            // Recover the feature index from the original track.
            for (const TrackObservation& original : model.points[p].observations) {
                if (static_cast<int>(original.camera) == o.camera) {
                    point.observations.push_back(original);
                    break;
                }
            }
        }

        point.meanError = static_cast<float>(errorSum / static_cast<double>(observationsOfPoint[p].size()));
        points.push_back(std::move(point));
    }

    model.points = std::move(points);
    return true;
}


bool loadSparseModel(const std::string& path, SparseModel& model)
{
    std::ifstream file(path, std::ios::binary);

    if (!file.is_open()) {
        std::cerr << "BundleAdjustment: could not open '" << path << "'" << std::endl;
        return false;
    }

    auto readU32 = [&]() { uint32_t value = 0; file.read(reinterpret_cast<char*>(&value), sizeof(value)); return value; };
    auto readF32 = [&]() { float value = 0.0f; file.read(reinterpret_cast<char*>(&value), sizeof(value)); return value; };

    const uint32_t magic = readU32();
    const uint32_t version = readU32();
    const uint32_t cameraCount = readU32();
    const uint32_t pointCount = readU32();

    if (!file || magic != kSparseMagic || version != kVersion) {
        std::cerr << "BundleAdjustment: invalid sparse model '" << path << "'" << std::endl;
        return false;
    }

    model.cameras.assign(cameraCount, SparseCamera());

    for (SparseCamera& camera : model.cameras) {
        const uint32_t nameLength = readU32();
        if (!file || nameLength > 4096) return false;

        camera.name.resize(nameLength);
        file.read(camera.name.data(), static_cast<std::streamsize>(nameLength));
        camera.registered = readU32() != 0;
        camera.fx = readF32();
        camera.fy = readF32();
        camera.cx = readF32();
        camera.cy = readF32();
        for (float& value : camera.R) value = readF32();
        for (float& value : camera.t) value = readF32();
    }

    model.points.assign(pointCount, SparsePoint());

    for (SparsePoint& point : model.points) {
        point.x = readF32();
        point.y = readF32();
        point.z = readF32();

        uint8_t colour[4] = {};
        file.read(reinterpret_cast<char*>(colour), 4);
        point.r = colour[0];
        point.g = colour[1];
        point.b = colour[2];

        point.meanError = readF32();

        const uint32_t observationCount = readU32();
        if (!file || observationCount > cameraCount) {
            std::cerr << "BundleAdjustment: corrupt sparse model '" << path << "'" << std::endl;
            return false;
        }

        point.observations.resize(observationCount);
        for (TrackObservation& observation : point.observations) {
            observation.camera = readU32();
            observation.feature = readU32();
        }
    }

    if (!file) {
        std::cerr << "BundleAdjustment: truncated sparse model '" << path << "'" << std::endl;
        return false;
    }

    return true;
}


bool runBundleAdjustmentMode()
{
    namespace fs = std::filesystem;

    std::cout << "\n=============== Bundle Adjustment Mode ===============" << std::endl;

    const fs::path input = fs::path(Settings::triangulationFolder) / "sparse.bin";

    if (!fs::exists(input)) {
        std::cout << "ERROR: run Triangulation first (missing " << input.string() << ")." << std::endl;
        return false;
    }

    if (!Function::createDirectory(Settings::bundleAdjustmentFolder)) return false;

    SparseModel model;
    if (!loadSparseModel(input.string(), model)) return false;

    // Keypoint positions of the registered cameras
    std::vector<SuperPointFeatures> features(model.cameras.size());

    for (size_t c = 0; c < model.cameras.size(); c++) {
        if (!model.cameras[c].registered) continue;

        const std::string path =
            (fs::path(Settings::featureFolder) / (model.cameras[c].name + "_superpoint.bin")).string();

        if (!Geometry::loadFeatures(path, features[c])) {
            std::cout << "BundleAdjustment: missing features for '" << model.cameras[c].name
                << "', camera dropped." << std::endl;
            model.cameras[c].registered = false;
        }
    }

    BundleAdjustmentConfig config;
    BundleAdjustmentReport report;

    const size_t pointsBefore = model.points.size();

    if (!bundleAdjust(model, features, config, report)) {
        std::cout << "ERROR: bundle adjustment failed!" << std::endl;
        return false;
    }

    std::cout << "\nBundle adjustment summary:" << std::endl;
    std::cout << "  reprojection RMS " << report.rmsBefore << " px -> " << report.rmsAfter
        << " px (median " << report.medianAfter << " px)" << std::endl;
    std::cout << "  " << report.iterations << " iterations, focal length x" << report.focalScale << std::endl;
    std::cout << "  " << model.points.size() << " / " << pointsBefore << " points kept ("
        << report.removedObservations << " outlier observations removed)" << std::endl;

    if (std::fabs(report.focalScale - 1.0) > 0.2) {
        std::cout << "WARNING: the focal length moved by more than 20% from EXIF; check the result." << std::endl;
    }

    const fs::path folder(Settings::bundleAdjustmentFolder);

    const bool saved = Triangulator::save((folder / "sparse.bin").string(), model)
        && Triangulator::savePointsPly((folder / "points.ply").string(), model)
        && Triangulator::saveCamerasPly((folder / "cameras.ply").string(), model);

    if (saved) {
        std::cout << "Saved " << (folder / "sparse.bin").string() << ", points.ply and cameras.ply" << std::endl;
    } else {
        std::cout << "ERROR: Failed while writing the bundle adjustment output!" << std::endl;
    }

    std::cout << "======================================================" << std::endl;

    return saved;
}
