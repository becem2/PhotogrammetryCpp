#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "SuperPoint.h"
#include "Triangulation.h"


//-----------Configuration---------//

struct BundleAdjustmentConfig
{
    // Levenberg-Marquardt iterations per round.
    int maxIterations = 50;

    // Rounds of (optimize, then remove outlier observations).
    int rounds = 3;

    // Cauchy loss scale on the reprojection error (network pixels).
    double lossScale = 2.0;

    // After each round, observations reprojecting further than this are
    // removed, and points left with fewer than two observations go with them.
    double outlierThreshold = 4.0;

    // Refine one focal-length factor shared by every camera (one camera body
    // and lens). Off by default: with a narrow lens and mostly two-view
    // tracks, focal length and scene depth trade against each other, and on
    // the test dataset the factor drifted 7% without converging.
    bool refineFocal = false;

    bool verbose = true;
};


struct BundleAdjustmentReport
{
    double rmsBefore = 0.0;            // reprojection RMS of the input, pixels
    double rmsAfter = 0.0;             // after the last round
    double medianAfter = 0.0;
    int iterations = 0;                // over all rounds
    size_t removedObservations = 0;
    size_t removedPoints = 0;
    double focalScale = 1.0;           // refined focal / EXIF focal
};


//-----------Bundle adjustment (CPU, double precision)---------//
//
// Stage 4 of the 3D pipeline: jointly refines every registered camera
// (rotation and translation), every 3D point and, optionally, one shared
// focal-length factor, minimising the robust reprojection error of all
// observations. Levenberg-Marquardt on the normal equations, with the points
// eliminated by the Schur complement so only a dense
// (6 x cameras + 1)-sized camera system is factored.
//
// The gauge is fixed by holding the first camera (6 parameters) and one
// translation component of the camera farthest from it (the scale).
//
// features[c] must hold the keypoints of camera c (observations index them).
bool bundleAdjust(SparseModel& model, const std::vector<SuperPointFeatures>& features,
    const BundleAdjustmentConfig& config, BundleAdjustmentReport& report);

// Reads a file written by Triangulator::save.
bool loadSparseModel(const std::string& path, SparseModel& model);

// Bundle adjustment mode entry point: reads Resources/Triangulation/sparse.bin
// and writes Resources/BundleAdjustment/{sparse.bin, points.ply, cameras.ply}.
bool runBundleAdjustmentMode();
