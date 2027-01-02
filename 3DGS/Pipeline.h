#pragma once

#include <vector>
#include <string>
#include "SuperPoint.h"
#include "Function.h"

// Everything the pipeline stages need to share
struct ImageSet
{
	std::vector<std::string> paths;     // every readable image, sorted

	std::vector<ImageSize> sources;     // size of each photo, same order as paths

	// Filled by extractFeatures, same order in all three
	std::vector<std::string> names;
	std::vector<SuperPointFeatures> features;
	std::vector<std::vector<unsigned char>> previews;    // RGBA thumbnails
};

namespace Pipeline
{
	// Pipeline stages
	bool loadImageSet(ImageSet& images);
	void extractFeatures(ImageSet& images);
	void matchImages(const ImageSet& images);
	void printTimingSummary(double superPointSeconds, double superGlueSeconds);

	// Mode execution functions
	bool runFeatureDetectionMode();
	bool runTrainingMode();
}
