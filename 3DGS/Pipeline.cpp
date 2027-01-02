#include "Pipeline.h"
#include "Gpu.h"
#include "Settings.h"
#include "Function.h"
#include "SuperGlue.h"
#include "stb_image.h"
#include "TrainingMode.h"
#include "TiledExtractor.h"
#include "Geometry.h"
#include "Window.h"

#include <algorithm>
#include <iostream>
#include <filesystem>
#include <map>
#include <set>
#include <cstring>
#include <chrono>

namespace Pipeline
{
	// ---------Find The Images And Decide The Sizes---------
	bool loadImageSet(ImageSet& images)
	{
		int filesCounter = 0;

		if (!Function::collectImagePaths(Settings::imageFolder, images.paths, filesCounter)) {
			return false;
		}

		const int imageCounter = static_cast<int>(images.paths.size());

		std::cout << "Found " << filesCounter
			<< " files in the '" << Settings::imageFolder
			<< "' folder " << imageCounter
			<< " of them are images" << std::endl;

		for (int i = 0; i < imageCounter; i++) {
			std::cout << "Image number " << i
				<< " : '" << images.paths[i] << "'" << std::endl;
		}

		if (imageCounter == 0) {
			std::cout << "No images found!" << std::endl;
			return false;
		}


		// Photos may differ in size (cropped or undistorted video frames, several
		// cameras, portrait and landscape). Results are named after the file
		// without its extension, so two photos cannot share that name.
		std::vector<std::string> readable;
		std::set<std::string> stems;
		std::map<std::pair<int, int>, int> sizes;

		for (const std::string& path : images.paths) {
			ImageSize source;
			int channels = 0;

			if (!stbi_info(path.c_str(), &source.width, &source.height, &channels) || source.width < 64 || source.height < 64) {
				std::cout << "Skipping '" << path << "': not a readable image of at least 64 x 64 pixels." << std::endl;
				continue;
			}
			if (!stems.insert(std::filesystem::path(path).stem().string()).second) {
				std::cout << "Skipping '" << path << "': another photo has the same name." << std::endl;
				continue;
			}

			readable.push_back(path);
			images.sources.push_back(source);
			sizes[{ source.width, source.height }]++;
		}

		images.paths = std::move(readable);

		if (images.paths.empty()) {
			std::cout << "No readable images found!" << std::endl;
			return false;
		}

		std::cout << "\n" << images.paths.size() << " photos in " << sizes.size() << " size(s), "
			<< sizes.begin()->first.first << " x " << sizes.begin()->first.second << " to "
			<< sizes.rbegin()->first.first << " x " << sizes.rbegin()->first.second
			<< "; each is scaled to at most " << Settings::maxLongSide << " px for SuperPoint" << std::endl;

		return true;
	}


	// ---------SuperPoint: Keypoints + Descriptors Of Every Image---------
	void extractFeatures(ImageSet& images)
	{
		// ---------Configuration---------
		SuperPointConfig config;

		config.nmsRadius = 4;
		config.borderSize = 4;
		config.detectionThreshold = 0.005f;
		config.maxKeypoints = 4096;

		config.shaderDirectory = "Resources/Shaders/";

		// The fine-tuned detector is used as soon as Mode 3 has produced it
		config.weightsPath = std::filesystem::exists(Settings::trainedWeights)
			? Settings::trainedWeights : Settings::superPointWeights;

		std::cout << "SuperPoint weights: " << config.weightsPath << std::endl;

		config.verbose = false;     // one summary line per photo is printed by the tiled extractor


		// ---------Initialization---------
		// Creates the textures, compiles the shaders, loads weights.bin
		// and allocates the keypoint buffers.

		// The network is created for one TILE (or for the whole photo when it is smaller)
		// and slid over the photo: VRAM and the length of every GPU command stay small at 4K.
		TiledConfig tiling;

		tiling.tileWidth = Settings::tileWidth;
		tiling.tileHeight = Settings::tileHeight;

		// The network needs about 570 bytes per tile pixel (1 GB for a full tile):
		// smaller tiles when the graphics card does not have that to spare.
		const size_t freeMemory = Gpu::freeMemory();      // 0 = unknown
		while (freeMemory > 0 && tiling.tileWidth > 400
			&& static_cast<size_t>(tiling.tileWidth) * tiling.tileHeight * 570 > freeMemory / 10 * 7) {
			tiling.tileWidth = tiling.tileWidth * 3 / 4 / 8 * 8;
			tiling.tileHeight = tiling.tileHeight * 3 / 4 / 8 * 8;
		}
		if (tiling.tileWidth != Settings::tileWidth) {
			std::cout << "Little free video memory: SuperPoint uses tiles of " << tiling.tileWidth << " x "
				<< tiling.tileHeight << std::endl;
		}

		tiling.margin = Settings::tileMargin;
		tiling.maxKeypoints = static_cast<size_t>(Settings::maxMergedKeypoints);
		tiling.nmsRadius = config.nmsRadius;
		tiling.verbose = true;

		// Photos with the same tile size are processed together, so the network is
		// only rebuilt when the tile size changes. Results go back in path order.
		struct Item
		{
			size_t index = 0;
			ImageSize network;
			int tileWidth = 0, tileHeight = 0;
		};

		std::vector<Item> items(images.paths.size());

		for (size_t i = 0; i < items.size(); i++) {
			items[i].index = i;
			items[i].network = Function::computeNetworkSize(images.sources[i], Settings::maxLongSide);
			TiledExtractor::tileSizeFor(items[i].network.width, items[i].network.height, tiling,
				items[i].tileWidth, items[i].tileHeight);
		}

		std::stable_sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
			return std::pair(a.tileWidth, a.tileHeight) < std::pair(b.tileWidth, b.tileHeight);
		});

		struct Result
		{
			bool ok = false;
			SuperPointFeatures features;
			std::vector<unsigned char> preview;
		};

		std::vector<Result> results(images.paths.size());

		SuperPoint superPoint(config);
		int tileWidth = 0;
		int tileHeight = 0;
		std::vector<unsigned char> networkPixels;


		// ---------Process Every Image---------
		for (const Item& item : items) {

			const size_t i = item.index;
			const std::string& path = images.paths[i];
			const ImageSize source = images.sources[i];
			const ImageSize network = item.network;

			// Keep the window responsive so Windows does not close a long run as "not responding".
			glfwPollEvents();

			// Reuse the saved features when allowed (SuperPoint is deterministic).
			{
				const std::filesystem::path existing = std::filesystem::path(Settings::featureFolder) /
					(std::filesystem::path(path).stem().string() + "_superpoint.bin");
				SuperPointFeatures cached;
				if (Settings::reuseFeatures && std::filesystem::exists(existing)
					&& Geometry::loadFeatures(existing.string(), cached)) {
					cached.imageWidth = network.width;
					cached.imageHeight = network.height;
					std::cout << "Image number " << i << ": reusing " << existing.string()
						<< " (" << cached.count() << " keypoints)" << std::endl;
					results[i].ok = true;                // no match picture for reused photos
					results[i].features = std::move(cached);
					continue;
				}
			}

			// Load (always as RGBA, which is what SuperPoint::extract expects)
			int imageWidth = 0;
			int imageHeight = 0;
			int imageChannels = 0;

			unsigned char* imageData = stbi_load(path.c_str(), &imageWidth, &imageHeight, &imageChannels, 4);

			if (!imageData) {
				std::cout << "Failed to load image number " << i << std::endl;
				continue;
			}

			std::cout << "\nImage number " << i
				<< " Loaded : '" << path
				<< "' Width : " << imageWidth
				<< " Height : " << imageHeight
				<< " Channels : " << imageChannels
				<< std::endl;

			if (item.tileWidth != tileWidth || item.tileHeight != tileHeight) {
				tileWidth = item.tileWidth;
				tileHeight = item.tileHeight;
				std::cout << "SuperPoint tile : " << tileWidth << " x " << tileHeight << std::endl;

				if (!superPoint.initialize(tileWidth, tileHeight)) {
					std::cout << "ERROR: SuperPoint failed to initialize!" << std::endl;
					stbi_image_free(imageData);
					return;
				}
			}

			networkPixels.resize(static_cast<size_t>(network.width) * network.height * 4);


			// Downscale to the network resolution
			if (network.width == imageWidth && network.height == imageHeight) {
				std::memcpy(networkPixels.data(), imageData, networkPixels.size());
			}
			else {
				Function::resizeAreaRGBA(imageData, source, networkPixels.data(), network);
			}

			stbi_image_free(imageData);


			// Run SuperPoint
			SuperPointFeatures features;

			if (!TiledExtractor::extract(superPoint, networkPixels.data(),
				network.width, network.height, tiling, features)) {
				std::cout << "ERROR: SuperPoint failed on image number " << i << std::endl;
				continue;
			}


			// Save the features
			const std::filesystem::path inputPath(path);

			const std::filesystem::path outputPath =
				std::filesystem::path(Settings::featureFolder) /
				(inputPath.stem().string() + "_superpoint.bin");

			if (SuperPoint::save(outputPath.string(), features)) {
				std::cout << "Feature file saved: " << outputPath.string() << std::endl;
			}
			else {
				std::cout << "ERROR: Failed while writing feature file!" << std::endl;
			}


			// Results
			const SuperPointConfig& used = superPoint.getConfig();

			std::cout << "\nSuperPoint completed for image " << path << std::endl;

			std::cout << "Image dimensions (network input): "
				<< features.imageWidth << " x " << features.imageHeight
				<< "  (full photo " << source.width << " x " << source.height << ")" << std::endl;

			std::cout << "NMS radius: " << used.nmsRadius << std::endl;
			std::cout << "Detection threshold: " << used.detectionThreshold << std::endl;
			std::cout << "Border removal: " << used.borderSize << " pixels" << std::endl;
			std::cout << "Final keypoints: " << features.count() << std::endl;
			std::cout << "Descriptor dimension: " << SuperPointFeatures::DescriptorDimension << std::endl;


			// Keep everything SuperGlue and the match pictures need.
			// networkPixels still holds this image at network resolution.

			if (Settings::saveMatchPictures) {
				const ImageSize preview = Function::scaleSize(network, Settings::previewScale);
				results[i].preview.resize(static_cast<size_t>(preview.width) * preview.height * 4);
				Function::resizeAreaRGBA(networkPixels.data(), network, results[i].preview.data(), preview);
			}

			results[i].ok = true;
			results[i].features = std::move(features);
		}

		for (size_t i = 0; i < results.size(); i++) {
			if (!results[i].ok) continue;
			images.names.push_back(std::filesystem::path(images.paths[i]).stem().string());
			images.features.push_back(std::move(results[i].features));
			images.previews.push_back(std::move(results[i].preview));
		}

	} // SuperPoint is destroyed here, while the OpenGL context is still current.


	// ---------SuperGlue: Match The Images And Draw The Result---------
	void matchImages(const ImageSet& images)
	{
		if (images.features.size() < 2) {
			std::cout << "\nSuperGlue skipped: at least two images with features are required." << std::endl;
			return;
		}


		// ---------Configuration---------
		SuperGlueConfig config;

		config.sinkhornIterations = 100;
		config.matchThreshold = 0.2f;
		config.maxKeypoints = 1024;

		config.shaderDirectory = "Resources/Shaders/";
		config.weightsPath = "Resources/Weights/superglue_indoor.bin";   // or superglue_outdoor.bin

		config.verbose = true;


		// ---------Initialization---------
		SuperGlue superGlue(config);

		if (!Function::createDirectory(Settings::matchFolder)) {
			return;
		}

		if (!superGlue.initialize()) {
			std::cout << "ERROR: SuperGlue failed to initialize!" << std::endl;
			return;
		}

		// Only a warning if this fails: the match files are still written
		Function::createDirectory(Settings::visualizationFolder);


		// ---------Match Image Pairs---------
		for (size_t a = 0; a + 1 < images.features.size(); a++) {

			const size_t lastB = Settings::matchAllPairs
				? images.features.size() - 1
				: std::min(images.features.size() - 1, a + static_cast<size_t>(std::max(1, Settings::matchNeighbours)));

			for (size_t b = a + 1; b <= lastB; b++) {

				glfwPollEvents();

				const std::string pairName = images.names[a] + "_" + images.names[b];

				std::cout << "\nSuperGlue: '" << images.names[a]
					<< "' <-> '" << images.names[b] << "'" << std::endl;

				SuperGlueMatches matches;

				if (!superGlue.match(images.features[a], images.features[b], matches)) {
					std::cout << "ERROR: SuperGlue failed on this pair." << std::endl;
					continue;
				}


				// Match file (.bin)
				const std::filesystem::path matchPath =
					std::filesystem::path(Settings::matchFolder) / (pairName + "_superglue.bin");

				if (SuperGlue::save(matchPath.string(), matches)) {
					std::cout << "Match file saved: " << matchPath.string() << std::endl;
				}
				else {
					std::cout << "ERROR: Failed while writing match file!" << std::endl;
				}

				std::cout << "Keypoints used: "
					<< matches.keypointCount0 << " / "
					<< matches.keypointCount1 << std::endl;

				std::cout << "Matches: " << matches.count() << std::endl;


				if (!Settings::saveMatchPictures || images.previews[a].empty() || images.previews[b].empty()) {
					continue;   // pictures off, or features were reused (no thumbnails)
				}

				// The side-by-side picture needs two photos of the same size
				const ImageSize network{ images.features[a].imageWidth, images.features[a].imageHeight };
				if (images.features[b].imageWidth != network.width || images.features[b].imageHeight != network.height) {
					continue;
				}

				// Network-resolution keypoint coordinates -> preview coordinates
				const ImageSize preview = Function::scaleSize(network, Settings::previewScale);
				const float previewScaleX = static_cast<float>(preview.width) / static_cast<float>(network.width);
				const float previewScaleY = static_cast<float>(preview.height) / static_cast<float>(network.height);

				// Match picture (.jpg)
				const std::filesystem::path picturePath =
					std::filesystem::path(Settings::visualizationFolder) / (pairName + "_matches.jpg");

				if (Function::saveMatchVisualization(picturePath.string(),
					images.previews[a].data(), images.previews[b].data(),
					preview, previewScaleX, previewScaleY,
					images.features[a], images.features[b], matches)) {

					std::cout << "Match picture saved: " << picturePath.string() << std::endl;
				}
				else {
					std::cout << "ERROR: Failed while writing match picture!" << std::endl;
				}
			}
		}

	} // SuperGlue is destroyed here, while the OpenGL context is still current.


	// ---------Timing Summary---------
	void printTimingSummary(double superPointSeconds, double superGlueSeconds)
	{
		std::cout << "\n=============== Execution Time ===============" << std::endl;

		std::cout << "SuperPoint : " << Function::formatDuration(superPointSeconds) << std::endl;
		std::cout << "SuperGlue  : " << Function::formatDuration(superGlueSeconds) << std::endl;
		std::cout << "Combined   : " << Function::formatDuration(superPointSeconds + superGlueSeconds) << std::endl;

		std::cout << "==============================================" << std::endl;
	}


	// ---------Feature Detection Mode---------
	bool runFeatureDetectionMode()
	{
		std::cout << "\n=============== Feature Detection Mode ===============" << std::endl;

		// Prepare
		ImageSet images;

		if (!loadImageSet(images) ||
			!Function::createDirectory(Settings::featureFolder)) {
			return false;
		}

		// Run pipeline with timing
		using Clock = std::chrono::steady_clock;

		const auto superPointStart = Clock::now();

		extractFeatures(images);

		const auto superPointEnd = Clock::now();

		matchImages(images);

		const auto superGlueEnd = Clock::now();

		const double superPointSeconds = std::chrono::duration<double>(superPointEnd - superPointStart).count();
		const double superGlueSeconds = std::chrono::duration<double>(superGlueEnd - superPointEnd).count();

		Gpu::printReport();

		// Print summary
		printTimingSummary(superPointSeconds, superGlueSeconds);

		return true;
	}


	// ---------Training Mode---------
	bool runTrainingMode()
	{
		std::cout << "\n=============== Training Mode ===============" << std::endl;

		// Create training configuration
		TrainingMode::TrainingConfig trainConfig;
		trainConfig.trainingImagesFolder = Settings::trainingImagesFolder;
		trainConfig.pseudoLabelsFolder = Settings::pseudoLabelsFolder;
		trainConfig.networkWidth = Settings::defaultNetworkWidth;
		trainConfig.networkHeight = Settings::defaultNetworkHeight;

		// Run training
		return TrainingMode::runTraining(trainConfig);
	}
}
