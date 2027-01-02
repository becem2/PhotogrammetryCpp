// Windows / DXGI (must come before glad.h, which Gpu.h pulls in)
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#pragma comment(lib, "dxgi.lib")
#endif

#include "Gpu.h"
#include "Settings.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <thread>
#include <vector>

#ifdef _WIN32
// On laptops with two GPUs, ask the driver for the fast one.
extern "C" {
    __declspec(dllexport) unsigned long NvOptimusEnablement = 1;
    __declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}
#endif

namespace
{
    using Clock = std::chrono::steady_clock;
    using Box = std::array<GLuint, 3>;

    // Longest GPU command while somebody uses the PC / while nobody does.
    // At 60 Hz the desktop needs the GPU every 16.7 ms.
    constexpr double kActiveSliceMs = 5.0;
    constexpr double kIdleSliceMs = 12.0;

    // Share of the time the GPU works for us while somebody uses the PC. Short slices and low priority
    // keep the PC responsive. Longer pauses do not help, and make the card lower its clock speed:
    // on an RX 6650 XT, 0.5 was almost 3 times slower than 0.8 with the same response time.
    constexpr double kActiveShare = 0.8;

    // No mouse or keyboard for this long = nobody is using the PC
    constexpr unsigned kIdleAfterMs = 30000;

    // A dispatch is cut into at most about this many slices, whatever the measurements say.
    constexpr uint64_t kMaxSlices = 128;

    // What we know about one shader at one dispatch size (see Work). A GPU runs many groups side by side, so a slice takes
    // max(shortestMs, groups * msPerGroup): cutting below shortestMs only wastes time.
    struct Speed
    {
        double shortestMs = 0.0;                  // fastest slice so far; the first one is a single group
        double msPerGroup = 0.0;
        uint64_t largestSlice = 0;                // biggest slice so far; 0 = never measured
    };


    // The same shader can be cheap or costly per group (a network layer with 3 or with 512 inputs),
    // so speeds are kept per shader and dispatch size, rounded to a power of two per axis.
    using Work = std::array<GLuint, 4>;           // program, log2 of the groups in x, y, z

    std::map<Work, Speed> speeds;

    struct Pending
    {
        Work work{};
        uint64_t groups = 0;
    };

    constexpr size_t kMaxBatch = 256;             // dispatches per batch, each with its own timer

    bool pacing = false;
    bool gentlePriority = false;

    std::vector<Pending> batch;                   // dispatches sent since the last submit()
    double batchMs = 0.0;                         // their expected GPU time
    std::vector<GLuint> timers;
    double pauseOwedMs = 0.0;

    const char* environment(const char* name, std::string& storage)
    {
        char* value = nullptr;
        size_t length = 0;
        if (_dupenv_s(&value, &length, name) != 0 || value == nullptr) return nullptr;
        storage = value;
        free(value);
        return storage.c_str();
    }

#ifdef _WIN32
    IDXGIAdapter3* openAdapter = nullptr;         // the adapter OpenGL runs on
    DXGI_ADAPTER_DESC1 adapterDescription{};

    std::string narrow(const wchar_t* text)
    {
        std::string result;
        for (; *text; ++text) result += *text < 128 ? static_cast<char>(*text) : '?';
        return result;
    }

    // Below-normal priority for our CPU threads and our GPU commands, so Windows serves other programs first.
    void setGentlePriority(bool gentle)
    {
        gentlePriority = gentle;
        SetPriorityClass(GetCurrentProcess(), gentle ? BELOW_NORMAL_PRIORITY_CLASS : NORMAL_PRIORITY_CLASS);

        using SetGpuPriority = LONG(WINAPI*)(HANDLE, int);      // D3DKMT_SCHEDULINGPRIORITYCLASS
        static const auto setGpuPriority = reinterpret_cast<SetGpuPriority>(
            GetProcAddress(LoadLibraryW(L"gdi32.dll"), "D3DKMTSetProcessSchedulingPriorityClass"));
        if (setGpuPriority) setGpuPriority(GetCurrentProcess(), gentle ? 1 : 2);     // 1 = below normal, 2 = normal
    }

    bool userIsActive()
    {
        // For tests: GPU_USER=active or GPU_USER=idle
        static std::string text;
        static const char* forced = environment("GPU_USER", text);
        if (forced) return text != "idle";

        LASTINPUTINFO info{ sizeof(LASTINPUTINFO) };
        return !GetLastInputInfo(&info) || GetTickCount() - info.dwTime < kIdleAfterMs;
    }

    void sleepMs(double ms)
    {
        // A normal sleep can last 15 ms; this timer is precise to about 0.5 ms (Windows 10 1803 and later).
        static const HANDLE precise = CreateWaitableTimerExW(nullptr, nullptr,
            CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);

        LARGE_INTEGER due;
        due.QuadPart = -static_cast<LONGLONG>(ms * 10000.0);
        if (precise && SetWaitableTimer(precise, &due, 0, nullptr, nullptr, FALSE)) {
            WaitForSingleObject(precise, INFINITE);
            return;
        }
        std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms));
    }
#else
    void setGentlePriority(bool gentle) { gentlePriority = gentle; }
    bool userIsActive() { return true; }
    void sleepMs(double ms) { std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms)); }
#endif

    double sliceMs()
    {
        return userIsActive() ? kActiveSliceMs : kIdleSliceMs;
    }

    // Groups that fit in one slice of this shader
    uint64_t sliceLimit(const Speed& speed)
    {
        if (speed.largestSlice == 0) return 1;

        const double target = std::max(sliceMs(), 1.5 * speed.shortestMs);
        const double groups = target / std::max(speed.msPerGroup, 1e-9);
        // Slices grow step by step: a longer one than ever before may cost more than expected.
        return static_cast<uint64_t>(std::clamp(groups, 1.0, 4.0 * static_cast<double>(speed.largestSlice)));
    }

    void learn(Speed& speed, uint64_t groups, double ms)
    {
        const bool first = speed.largestSlice == 0;
        // A small leftover slice says nothing about the time per group.
        const bool telling = first || groups * 4 >= std::min(sliceLimit(speed), speed.largestSlice);

        speed.shortestMs = first ? ms : std::min(speed.shortestMs, ms);

        if (telling) {
            double measured = ms / static_cast<double>(groups);
            // No longer than a single group: the GPU was not full yet, so try 4 times as many.
            if (groups >= speed.largestSlice && ms <= 1.5 * speed.shortestMs) measured /= 4.0;

            // Slower than expected counts at once, faster only gradually: short slices matter more.
            speed.msPerGroup = first || measured > speed.msPerGroup || groups > speed.largestSlice
                ? measured : 0.5 * (speed.msPerGroup + measured);
        }
        speed.largestSlice = std::max(speed.largestSlice, groups);
    }

    // Sends the batch to the GPU, waits for it, learns from its duration and leaves the GPU free.
    void submit()
    {
        if (batch.empty()) return;

        const GLsync fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        GLenum state = GL_TIMEOUT_EXPIRED;
        while (state == GL_TIMEOUT_EXPIRED) {
            state = glClientWaitSync(fence, GL_SYNC_FLUSH_COMMANDS_BIT, 100000000);      // 100 ms
        }
        glDeleteSync(fence);

        double ms = 0.0;
        for (size_t i = 0; i < batch.size(); ++i) {
            GLuint64 nanoseconds = 0;
            glGetQueryObjectui64v(timers[i], GL_QUERY_RESULT, &nanoseconds);
            const double duration = std::max(nanoseconds / 1e6, 1e-4);
            ms += duration;

            learn(speeds[batch[i].work], batch[i].groups, duration);
        }

        batch.clear();
        batchMs = 0.0;

        if (!userIsActive()) {
            pauseOwedMs = 0.0;
            return;
        }

        pauseOwedMs += ms * (1.0 / kActiveShare - 1.0);
        if (pauseOwedMs >= 1.0) {
            const auto start = Clock::now();
            sleepMs(pauseOwedMs);
            pauseOwedMs -= std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            pauseOwedMs = std::max(pauseOwedMs, -5.0);
        }
    }

    void send(const Work& work, GLint offsetLocation, const Box& offset, const Box& size)
    {
        const uint64_t groups = static_cast<uint64_t>(size[0]) * size[1] * size[2];
        const Speed& speed = speeds[work];
        const bool learning = groups > speed.largestSlice;       // longer than ever: time it on its own
        const double expected = std::max(speed.shortestMs, speed.msPerGroup * static_cast<double>(groups));

        if (learning || batchMs + expected > sliceMs() || batch.size() == kMaxBatch) submit();

        if (offsetLocation >= 0) glUniform3ui(offsetLocation, offset[0], offset[1], offset[2]);

        if (timers.empty()) {
            timers.resize(kMaxBatch);
            glGenQueries(static_cast<GLsizei>(kMaxBatch), timers.data());
        }
        glBeginQuery(GL_TIME_ELAPSED, timers[batch.size()]);
        glDispatchCompute(size[0], size[1], size[2]);
        glEndQuery(GL_TIME_ELAPSED);

        batch.push_back({ work, groups });
        batchMs += expected;

        if (learning || batchMs >= 0.9 * sliceMs()) submit();
    }

    // smallest: never cut into slices of fewer groups than this (except while learning)
    void sendInSlices(const Work& work, GLint offsetLocation, Box offset, Box size, uint64_t smallest)
    {
        const auto limitNow = [&] {
            const Speed& speed = speeds[work];
            return speed.largestSlice < smallest ? sliceLimit(speed) : std::max(sliceLimit(speed), smallest);
        };

        const uint64_t total = static_cast<uint64_t>(size[0]) * size[1] * size[2];
        if (offsetLocation < 0 || total <= limitNow()) {
            send(work, offsetLocation, offset, size);
            return;
        }

        const size_t axis = std::max_element(size.begin(), size.end()) - size.begin();
        const uint64_t layer = total / size[axis];
        const GLuint end = offset[axis] + size[axis];

        while (offset[axis] < end) {
            const uint64_t limit = limitNow();
            size[axis] = static_cast<GLuint>(std::clamp<uint64_t>(limit / layer, 1, end - offset[axis]));
            if (layer > limit) sendInSlices(work, offsetLocation, offset, size, smallest);       // one layer is still too long
            else send(work, offsetLocation, offset, size);
            offset[axis] += size[axis];
        }
    }

    bool hasExtension(const std::string& name)
    {
        GLint count = 0;
        glGetIntegerv(GL_NUM_EXTENSIONS, &count);
        for (GLint i = 0; i < count; ++i) {
            const GLubyte* extension = glGetStringi(GL_EXTENSIONS, static_cast<GLuint>(i));
            if (extension && name == reinterpret_cast<const char*>(extension)) return true;
        }
        return false;
    }
}


namespace Gpu
{
    void initialize()
    {
#ifdef _WIN32
        const GLubyte* rendererText = glGetString(GL_RENDERER);
        const std::string renderer = rendererText ? reinterpret_cast<const char*>(rendererText) : "";

        IDXGIFactory1* factory = nullptr;
        if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) return;

        // The adapter whose name OpenGL reports, otherwise the one with the most memory.
        bool nameMatched = false;
        IDXGIAdapter1* adapter = nullptr;
        for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
            DXGI_ADAPTER_DESC1 description{};
            adapter->GetDesc1(&description);

            const bool matches = renderer.find(narrow(description.Description)) != std::string::npos;
            const bool better = openAdapter == nullptr || (matches && !nameMatched)
                || (matches == nameMatched && description.DedicatedVideoMemory > adapterDescription.DedicatedVideoMemory);

            IDXGIAdapter3* adapter3 = nullptr;
            if (!(description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) && better
                && SUCCEEDED(adapter->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adapter3)))) {
                if (openAdapter) openAdapter->Release();
                openAdapter = adapter3;
                adapterDescription = description;
                nameMatched = matches;
            }
            adapter->Release();
        }
        factory->Release();
#endif
    }

    size_t freeMemory()
    {
#ifdef _WIN32
        if (openAdapter == nullptr) return 0;

        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        if (FAILED(openAdapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) return 0;

        UINT64 budget = info.Budget;
        std::string text;
        if (environment("GPU_MEMORY_MB", text) && std::atoi(text.c_str()) > 0) {
            budget = static_cast<UINT64>(std::atoi(text.c_str())) * 1024 * 1024;
        }
        // Never 0 when the card is known: 0 means "unknown" to the callers.
        return static_cast<size_t>(budget > info.CurrentUsage ? budget - info.CurrentUsage : 1);
#else
        return 0;
#endif
    }

    void printReport()
    {
        const GLubyte* renderer = glGetString(GL_RENDERER);
        std::cout << "\nGPU: " << (renderer ? reinterpret_cast<const char*>(renderer) : "unknown") << std::endl;
#ifdef _WIN32
        if (openAdapter) {
            const double GB = 1024.0 * 1024.0 * 1024.0;
            std::cout << "Dedicated video memory: " << adapterDescription.DedicatedVideoMemory / GB
                << " GB, free for this program: " << freeMemory() / GB << " GB" << std::endl;
        }
#endif
        std::cout << "Workload: " << (Settings::workload == Workload::Smooth
            ? "smooth (the PC stays usable; faster when nobody uses it)" : "hard (everything for the pipeline)") << std::endl;
    }

    bool supportsSplatting(std::string& reason)
    {
        constexpr GLenum kSubgroupSize = 0x9532;
        constexpr GLenum kSubgroupStages = 0x9533;
        constexpr GLenum kSubgroupFeatures = 0x9534;
        constexpr GLint kComputeStage = 0x20;
        constexpr GLint kNeeded = 0x1 | 0x2 | 0x4 | 0x8;      // basic, vote, arithmetic, ballot

        GLint size = 0, stages = 0, features = 0;
        std::string text;
        const char* simulated = environment("GPU_NO_SUBGROUPS", text);

        if (!simulated && hasExtension("GL_KHR_shader_subgroup")) {
            glGetIntegerv(kSubgroupSize, &size);
            glGetIntegerv(kSubgroupStages, &stages);
            glGetIntegerv(kSubgroupFeatures, &features);
        }

        if (!(stages & kComputeStage) || (features & kNeeded) != kNeeded) {
            reason = "this graphics card or its driver does not support 'subgroups' (GL_KHR_shader_subgroup), "
                "which 3D Gaussian splatting needs. Updating the graphics driver may help.";
            return false;
        }
        if (size < 16) {      // GS_RadixScatter has room for 256 / 16 subgroups
            reason = "3D Gaussian splatting needs subgroups of at least 16 threads and this graphics card uses "
                + std::to_string(size) + ".";
            return false;
        }
        return true;
    }

    void setPacing(bool enabled)
    {
        if (!enabled) submit();
        pacing = enabled;
        setGentlePriority(enabled && Settings::workload == Workload::Smooth);
    }

    void dispatch(GLuint groupsX, GLuint groupsY, GLuint groupsZ)
    {
        if (groupsX == 0 || groupsY == 0 || groupsZ == 0) return;

        const bool smooth = pacing && Settings::workload == Workload::Smooth;
        if (smooth != gentlePriority) setGentlePriority(smooth);      // the setting changed during the run

        if (!smooth) {
            submit();
            glDispatchCompute(groupsX, groupsY, groupsZ);
            return;
        }

        GLint program = 0;
        glGetIntegerv(GL_CURRENT_PROGRAM, &program);
        const GLint offsetLocation = glGetUniformLocation(program, "uGroupOffset");

        const uint64_t total = static_cast<uint64_t>(groupsX) * groupsY * groupsZ;
        const Work work = { static_cast<GLuint>(program), static_cast<GLuint>(std::bit_width(groupsX)),
            static_cast<GLuint>(std::bit_width(groupsY)), static_cast<GLuint>(std::bit_width(groupsZ)) };
        sendInSlices(work, offsetLocation, { 0, 0, 0 }, { groupsX, groupsY, groupsZ }, total / kMaxSlices);

        // Later dispatches of this program may run unsliced.
        if (offsetLocation >= 0) glUniform3ui(offsetLocation, 0, 0, 0);
    }

    std::string makeSliceable(std::string source)
    {
        const auto replaceAll = [&source](const std::string& from, const std::string& to) {
            for (size_t at = source.find(from); at != std::string::npos; at = source.find(from, at + to.size())) {
                source.replace(at, from.size(), to);
            }
        };
        replaceAll("gl_GlobalInvocationID", "(gl_GlobalInvocationID + uGroupOffset * gl_WorkGroupSize)");
        replaceAll("gl_WorkGroupID", "(gl_WorkGroupID + uGroupOffset)");

        // The declaration goes after the #version and #extension lines, which must come first.
        size_t insertAt = 0;
        for (const char* directive : { "#version", "#extension" }) {
            const size_t at = source.rfind(directive);
            if (at == std::string::npos) continue;
            const size_t lineEnd = source.find('\n', at);
            insertAt = std::max(insertAt, lineEnd == std::string::npos ? source.size() : lineEnd + 1);
        }
        source.insert(insertAt, "uniform uvec3 uGroupOffset;\n");
        return source;
    }

    void forgetProgram(GLuint program)
    {
        std::erase_if(speeds, [program](const auto& entry) { return entry.first[0] == program; });
    }
}
