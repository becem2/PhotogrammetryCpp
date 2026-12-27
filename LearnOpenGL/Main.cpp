#define NOMINMAX
#define GLFW_INCLUDE_NONE

#include <iostream>

#include "Settings.h"
#include "Window.h"
#include "Pipeline.h"
#include "CommandLine.h"
#include "Function.h"
#include "Geometry.h"
#include "PoseEstimation.h"
#include "Triangulation.h"
#include "BundleAdjustment.h"
#include "SparseReconstruction.h"
#include "Viewer.h"
#include "GaussianSplatting.h"
#include "FullPipeline.h"
#include "Video.h"

int main(int argc, char** argv)
{
	CommandLine cli;

	if (!CommandLineParser::parseCommandLine(argc, argv, cli)) {
		return -1;
	}

	// If no CLI arguments provided (argc == 1), prompt user for mode selection
	if (argc == 1) {
		cli.mode = CommandLineParser::selectApplicationMode();
	}

	GLFWwindow* window = Window::createWindow();

	if (window == nullptr) {
		return -1;
	}

	Function::checkGPUMemory();


	// ---------Videos become folders of frames; photo folders stay as they are---------
	bool inputReady = true;

	switch (cli.mode) {
		case ApplicationMode::FeatureDetection:
		case ApplicationMode::Pose:
		case ApplicationMode::Triangulation:
		case ApplicationMode::Sparse:
		case ApplicationMode::GaussianSplatting:
		case ApplicationMode::FullPipeline:
			inputReady = Video::prepareInput(Settings::imageFolder);
			break;

		case ApplicationMode::PseudoLabels:
			if (!cli.options.inputFolder.empty()) inputReady = Video::prepareInput(cli.options.inputFolder);
			break;

		default:
			break;
	}

	if (!inputReady) {
		glfwDestroyWindow(window);
		glfwTerminate();
		return -1;
	}


	// ---------Route to appropriate mode---------
	bool success = false;

	switch (cli.mode) {

		case ApplicationMode::FeatureDetection:
		{
			std::cout << "\n>>> Starting Feature Detection Mode <<<" << std::endl;
			success = Pipeline::runFeatureDetectionMode();
			break;
		}

		case ApplicationMode::PseudoLabels:
		{
			std::cout << "\n>>> Starting Pseudo-Labels Mode <<<" << std::endl;
			success = CommandLineParser::runPseudoLabels(cli);
			break;
		}

		case ApplicationMode::Training:
		{
			std::cout << "\n>>> Starting Training Mode <<<" << std::endl;
			success = Pipeline::runTrainingMode();
			break;
		}

		case ApplicationMode::Geometry:
		{
			std::cout << "\n>>> Starting Geometry Verification Mode <<<" << std::endl;
			success = runGeometryMode();
			break;
		}

		case ApplicationMode::Pose:
		{
			std::cout << "\n>>> Starting Camera Pose Mode <<<" << std::endl;
			success = runPoseMode();
			break;
		}

		case ApplicationMode::Triangulation:
		{
			std::cout << "\n>>> Starting Triangulation Mode <<<" << std::endl;
			success = runTriangulationMode();
			break;
		}

		case ApplicationMode::BundleAdjustment:
		{
			std::cout << "\n>>> Starting Bundle Adjustment Mode <<<" << std::endl;
			success = runBundleAdjustmentMode();
			break;
		}

		case ApplicationMode::Sparse:
		{
			std::cout << "\n>>> Starting Sparse Reconstruction Mode <<<" << std::endl;
			success = runSparseReconstructionMode();
			break;
		}

		case ApplicationMode::GaussianSplatting:
		{
			std::cout << "\n>>> Starting 3D Gaussian Splatting <<<" << std::endl;
			success = runGaussianSplattingMode(window);
			break;
		}

		case ApplicationMode::FullPipeline:
		{
			std::cout << "\n>>> Starting Full Pipeline <<<" << std::endl;
			success = runFullPipelineMode(window);
			if (success) {
				// Show the result straight away; the viewer closes the window when done.
				std::cout << "\n>>> Opening the 3D Viewer on the result <<<" << std::endl;
				runViewerMode(window);
				return 0;
			}
			break;
		}

		case ApplicationMode::GaussianAnalyze:
		{
			success = runGaussianAnalysis();
			glfwDestroyWindow(window);
			glfwTerminate();
			return success ? 0 : -1;
		}

		case ApplicationMode::GaussianCheck:
		{
			std::cout << "\n>>> Gaussian Splatting Gradient Check <<<" << std::endl;
			success = runGaussianGradientCheck();
			break;
		}

		case ApplicationMode::Viewer:
		{
			std::cout << "\n>>> Starting 3D Viewer <<<" << std::endl;
			success = runViewerMode(window);   // runs its own loop and closes the window
			return success ? 0 : -1;
		}
	}


	// ---------Window---------
	Window::runRenderLoop(window);


	// ---------Cleanup---------
	Function::checkGPUMemory();

	return success ? 0 : -1;
}
