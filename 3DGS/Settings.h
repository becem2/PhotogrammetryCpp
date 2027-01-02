#pragma once

#include <string>

// How much of the PC the processing may take. See Gpu.h.
enum class Workload
{
	Smooth,    // the PC stays usable: short GPU commands, pauses while somebody uses it
	Hard       // everything for the pipeline: fastest, other programs may stutter
};

namespace Settings
{
	// Set with --workload smooth|hard. Can also be changed while a stage is running.
	inline Workload workload = Workload::Smooth;

	// Input/Output Folders
	// Photos and videos to reconstruct: a folder or one video file.
	// Set with --images <path> or --video <path> (or at the mode-11 prompt).
	inline std::string imageFolder = "Resources/Images";

	// 35 mm equivalent focal length of every photo, set with --focal35 <mm>.
	// 0 = read it from EXIF, or estimate it from the photos when there is none.
	inline double focal35 = 0.0;

	// Frames taken from each video: --frames <n> in total, or --video-fps <n> per second.
	// Both 0 = 2 per second, but 40 to 120 frames.
	inline int videoFrames = 0;
	inline double videoFps = 0.0;
	constexpr const char* videoFrameFolder = "Resources/VideoFrames";

	constexpr const char* featureFolder = "Resources/Features";
	constexpr const char* matchFolder = "Resources/Matches";
	constexpr const char* visualizationFolder = "Resources/Visualizations";
	constexpr const char* geometryFolder = "Resources/Geometry";
	constexpr const char* poseFolder = "Resources/Pose";
	constexpr const char* triangulationFolder = "Resources/Triangulation";
	constexpr const char* bundleAdjustmentFolder = "Resources/BundleAdjustment";
	constexpr const char* sparseFolder = "Resources/Sparse";
	constexpr const char* gaussianFolder = "Resources/GaussianSplatting";

	// Training Folders
	constexpr const char* pseudoLabelsFolder = "Resources/PseudoLabels";
	constexpr const char* trainingImagesFolder = "Resources/TrainingImages";

	// Photos are downscaled so that their longer side is at most this many pixels.
	// 4096 keeps 4K photos (3840 x 2160, 4000 x 3000, 4096 x ...) at full resolution.
	// SuperPoint then runs on TILES (see below), so VRAM no longer depends on the photo size.
	constexpr int maxLongSide = 4096;

	// Tiled SuperPoint: the network is created for ONE tile and slid over the photo.
	// 1600 x 1200 is a size that needs about 1 GB of VRAM; smaller tiles are used when less is free. Multiples of 8.
	constexpr int tileWidth = 1600;
	constexpr int tileHeight = 1200;

	// Keypoints closer than this to an inner tile edge are left to the neighbouring tile.
	// The network sees about 84 px around a point. Multiple of 8.
	constexpr int tileMargin = 48;

	// Keypoints kept per photo after the tiles are merged (best scores first)
	constexpr int maxMergedKeypoints = 8192;

	// SuperPoint weights: the fine-tuned file is used when it exists, otherwise the pretrained one
	constexpr const char* superPointWeights = "Resources/Weights/weights.bin";
	constexpr const char* trainedWeights = "Resources/Weights/weights_trained.bin";

	// Match pictures are drawn at this fraction of the network resolution
	constexpr float previewScale = 0.5f;

	// false : match each image with the next matchNeighbours images
	//         (with 3: 0-1, 0-2, 0-3, 1-2, 1-3, 1-4, ...)
	// true  : match every image with every later image
	constexpr bool matchAllPairs = true;    // the photos form several orbits: only all-pairs matching links them

	// Neighbours matched per image when matchAllPairs is false. More than one
	// lets the pose graph bridge a pair that fails geometric verification and
	// gives longer feature tracks.
	constexpr int matchNeighbours = 3;

	// true : feature mode loads an existing Features/<name>_superpoint.bin instead
	//        of running SuperPoint again (detection is deterministic), so only
	//        the matching is redone. Match pictures are skipped for those photos.
	constexpr bool reuseFeatures = true;

	// Writes a side-by-side match picture per pair to Visualizations/.
	// The full pipeline (mode 11) turns this off: with all-pairs matching
	// it would be one JPEG per pair (5,151 for 102 photos).
	inline bool saveMatchPictures = true;

	// Training settings: crops are taken from the photos at FULL resolution (no downscaling),
	// so the detector learns the scale it will see at inference.
	constexpr int defaultNetworkWidth = 1024;
	constexpr int defaultNetworkHeight = 768;
}
