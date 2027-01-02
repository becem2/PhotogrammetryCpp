#include "FullPipeline.h"

#include "Settings.h"
#include "Function.h"
#include "Gpu.h"
#include "Pipeline.h"
#include "Geometry.h"
#include "PoseEstimation.h"
#include "SparseReconstruction.h"
#include "GaussianSplatting.h"

#include <chrono>
#include <filesystem>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace
{
    namespace fs = std::filesystem;

    // Deletes the files (not sub-folders) that an earlier run left in a stage folder.
    size_t clearStageFolder(const char* folder)
    {
        size_t removed = 0;
        std::error_code error;
        if (!fs::exists(folder, error)) return 0;

        for (const auto& entry : fs::directory_iterator(folder, error)) {
            if (entry.is_regular_file(error) && fs::remove(entry.path(), error)) {
                ++removed;
            }
        }
        return removed;
    }

    struct StageTiming
    {
        std::string name;
        double seconds = 0.0;
    };
}

bool runFullPipelineMode(GLFWwindow* window)
{
    using Clock = std::chrono::steady_clock;

    std::cout << "\n=============== Full Pipeline: photos -> Gaussian splats ===============" << std::endl;
    std::cout << "Photos: " << Settings::imageFolder << std::endl;


    // ---------Check the photos---------
    std::vector<std::string> paths;
    int filesCounter = 0;

    if (!Function::collectImagePaths(Settings::imageFolder, paths, filesCounter) || paths.size() < 3) {
        std::cout << "ERROR: need at least 3 photos in '" << Settings::imageFolder << "' (found "
            << paths.size() << ")." << std::endl;
        return false;
    }

    const size_t n = paths.size();
    const size_t pairs = Settings::matchAllPairs ? n * (n - 1) / 2
        : n * static_cast<size_t>(Settings::matchNeighbours);
    std::cout << n << " photos, about " << pairs << " pairs to match"
        << (Settings::matchAllPairs ? " (every pair)" : "") << std::endl;


    // ---------Can this graphics card train splats?---------
    // Said now, not after the hours the earlier stages can take.
    std::string noSplatting;
    const bool splatting = Gpu::supportsSplatting(noSplatting);
    if (!splatting) {
        std::cout << "\nNOTE: " << noSplatting
            << "\nThe pipeline will stop after the sparse reconstruction: you get the 3D points and cameras, not the splats."
            << std::endl;
    }


    // ---------Clear results from an earlier photo set---------
    const char* stageFolders[] = {
        Settings::featureFolder, Settings::matchFolder, Settings::geometryFolder, Settings::poseFolder,
        Settings::triangulationFolder, Settings::bundleAdjustmentFolder, Settings::sparseFolder };

    size_t cleared = 0;
    for (const char* folder : stageFolders) cleared += clearStageFolder(folder);
    std::cout << "Cleared " << cleared << " files from earlier runs" << std::endl;

    // One match picture per pair would be thousands of JPEGs here.
    Settings::saveMatchPictures = false;


    // ---------Run the stages---------
    struct Stage
    {
        const char* name;
        std::function<bool()> run;
        const char* failure;
    };

    std::vector<Stage> stages = {
        { "Feature detection and matching", [] { return Pipeline::runFeatureDetectionMode(); },
          "SuperPoint or SuperGlue could not run on these photos." },
        { "Geometric verification", [] { return runGeometryMode(); },
          "No photo pair passed RANSAC: the photos may not overlap enough." },
        { "Camera poses", [] { return runPoseMode(); },
          "No pair gave a camera pose: the matches do not fit any camera motion." },
        { "Sparse reconstruction", [] { return runSparseReconstructionMode(); },
          "No reconstruction could be started: no pair with enough points and baseline." },
        { "3D Gaussian splatting", [window] { return runGaussianSplattingMode(window); },
          "Training stopped (window closed) or the photos could not be loaded." },
    };
    if (!splatting) stages.pop_back();

    std::vector<StageTiming> timings;
    const auto pipelineStart = Clock::now();
    bool ok = true;
    int index = 0;

    for (const Stage& stage : stages) {
        ++index;
        std::cout << "\n##### Stage " << index << " / " << std::size(stages) << ": " << stage.name << " #####" << std::endl;

        const auto start = Clock::now();
        const bool stageOk = stage.run();
        timings.push_back({ stage.name, std::chrono::duration<double>(Clock::now() - start).count() });

        if (!stageOk) {
            std::cout << "\nERROR: the pipeline stopped at stage " << index << " (" << stage.name << "). "
                << stage.failure << std::endl;
            ok = false;
            break;
        }
    }

    Settings::saveMatchPictures = true;


    // ---------Summary---------
    std::cout << "\n=============== Full Pipeline Summary ===============" << std::endl;
    for (const StageTiming& t : timings) {
        std::cout << "  " << t.name << ": " << Function::formatDuration(t.seconds) << std::endl;
    }
    std::cout << "  Total: " << Function::formatDuration(
        std::chrono::duration<double>(Clock::now() - pipelineStart).count()) << std::endl;

    if (ok) {
        if (splatting) {
            std::cout << "Result: " << Settings::gaussianFolder << "/point_cloud.ply"
                << " (sparse model in " << Settings::sparseFolder << ")" << std::endl;
        }
        else {
            std::cout << "Result: sparse model in " << Settings::sparseFolder << " (no splats: " << noSplatting << ")" << std::endl;
        }
    }
    std::cout << "=====================================================" << std::endl;

    return ok;
}
