#pragma once

#include <glad.h>

#include <cstddef>
#include <string>

// Which GPU we run on, how much of its memory is free, and how the compute work is sent to it.
//
// Every compute shader goes through Gpu::dispatch(). With Settings::workload == Smooth, a long
// dispatch is cut into short slices (measured on this GPU, so a slow card gets smaller ones) and
// the GPU is left free between them while somebody uses the PC. With Hard, the work is sent
// as it is. Settings::workload can change at any time, also during a run.
namespace Gpu
{
    // Call once, right after the OpenGL context is created.
    void initialize();

    // Name, dedicated VRAM and free memory of the GPU that OpenGL uses.
    void printReport();

    // Video memory this program can still use, in bytes (the Windows budget minus our usage).
    // 0 = unknown. The environment variable GPU_MEMORY_MB replaces the budget (to test small cards).
    size_t freeMemory();

    // False when this GPU cannot run the splatting shaders; reason then says why.
    bool supportsSplatting(std::string& reason);

    // The workload setting applies to processing, not to the viewer, which must stay fluid.
    void setPacing(bool enabled);

    // glDispatchCompute for the current program, following the workload setting.
    void dispatch(GLuint groupsX, GLuint groupsY, GLuint groupsZ);

    // Adds the uniform that lets dispatch() run a shader slice by slice. Used by the shader loaders.
    std::string makeSliceable(std::string source);

    // Forgets the measured speed of a program id (ids are reused by OpenGL).
    void forgetProgram(GLuint program);
}
