#pragma once

#include "Triangulation.h"


//-----------Configuration---------//

struct SparseReconstructionConfig
{
    // A camera is only added when at least this many of its keypoints see
    // points that are already in the model, and at least this many of them
    // agree with the estimated pose (PnP inliers).
    int minCorrespondences = 10;
    int minInliers = 8;

    // PnP: an observation is an inlier within this reprojection error (pixels).
    double pnpThreshold = 4.0;
    int pnpIterations = 200;

    // New points: same checks as the Triangulation stage.
    double maxReprojectionError = 4.0;
    double minTriangulationAngle = 1.5;   // degrees

    // The initial pair must have at least this median triangulation angle.
    double minInitialAngle = 3.0;         // degrees

    // A short bundle adjustment runs whenever the model has grown by this
    // fraction of cameras since the last one; a full one runs at the end.
    double adjustmentGrowth = 0.2;

    // Refine one focal-length factor shared by all cameras in every bundle
    // adjustment with at least minCamerasForFocal cameras. Set by the mode when
    // the focal length was estimated from the photos instead of read from EXIF.
    bool refineFocal = false;
    int minCamerasForFocal = 6;

    bool colorize = true;
};


//-----------Sparse reconstruction mode---------//
//
// Roadmap step "Sparse 3D reconstruction": incremental structure from motion
// over the pairwise poses and their feature tracks.
//
//   1. Start from the pair with the most verified points whose rays meet at
//      a useful angle, and triangulate its tracks.
//   2. Repeatedly add the camera that sees the most points already in the
//      model. Its rotation comes from its pairwise pose to a camera already
//      in the model; its translation by RANSAC over the 2D-3D matches (two
//      points per hypothesis); then all 6 pose parameters are refined.
//   3. Extend existing points with the new camera's observations and
//      triangulate tracks that now have two registered views.
//   4. Bundle adjustment as the model grows, and once more at the end.
//
// Reads Resources/Pose and Resources/Features; writes
// Resources/Sparse/{sparse.bin, points.ply, cameras.ply}.
bool runSparseReconstructionMode();
