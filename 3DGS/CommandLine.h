#pragma once

#include "PseudoLabels.h"

// Application modes
enum class ApplicationMode
{
	FeatureDetection,    // Normal feature extraction and matching
	PseudoLabels,        // Generate pseudo-labels for training
	Training,            // Train SuperPoint detector head
	Geometry,            // Fundamental matrix + RANSAC verification
	Pose,                // Camera pose from F + EXIF intrinsics
	Triangulation,       // Chain poses + multi-view triangulation
	BundleAdjustment,    // Joint refinement of cameras and points
	Sparse,              // Incremental sparse reconstruction (PnP + BA)
	Viewer,              // Interactive 3D view of a saved sparse model
	GaussianSplatting,   // Train 3D Gaussians from the sparse model and photos
	FullPipeline,        // Photos -> features -> geometry -> poses -> sparse -> Gaussian splats
	GaussianAnalyze,     // Report where the trained Gaussians are relative to the object
	GaussianCheck        // Finite-difference check of the splatting gradients
};

struct CommandLine
{
	ApplicationMode mode = ApplicationMode::FeatureDetection;
	bool pseudoLabels = false;  // For backwards compatibility with old CLI
	PseudoLabelOptions options;
	int cropWidth = 1024;
	int cropHeight = 768;
	std::string weights = "Resources/Weights/weights.bin";
};

namespace CommandLineParser
{
	bool parseCommandLine(int argc, char** argv, CommandLine& cli);
	bool runPseudoLabels(const CommandLine& cli);
	ApplicationMode selectApplicationMode();
}
