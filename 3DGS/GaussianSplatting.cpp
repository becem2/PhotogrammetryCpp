#define NOMINMAX
#include "GaussianSplatting.h"
#include "Gpu.h"

#include "Function.h"
#include "Settings.h"
#include "Triangulation.h"
#include "BundleAdjustment.h"
#include "stb_image.h"
#include "stb_image_write.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <atomic>
#include <future>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <thread>

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// GL helpers
// ---------------------------------------------------------------------------

namespace
{
    std::string readText(const std::string& path)
    {
        std::ifstream file(path, std::ios::binary);
        if (!file) return {};
        std::stringstream stream;
        stream << file.rdbuf();
        return stream.str();
    }

    GLint location(GLuint program, const char* name)
    {
        return glGetUniformLocation(program, name);
    }

    void setInt(GLuint p, const char* n, int v) { glUniform1i(location(p, n), v); }
    void setUint(GLuint p, const char* n, uint32_t v) { glUniform1ui(location(p, n), v); }
    void setFloat(GLuint p, const char* n, float v) { glUniform1f(location(p, n), v); }
    void setVec2(GLuint p, const char* n, float x, float y) { glUniform2f(location(p, n), x, y); }
    void setIvec2(GLuint p, const char* n, int x, int y) { glUniform2i(location(p, n), x, y); }
    void setVec3(GLuint p, const char* n, const float* v) { glUniform3f(location(p, n), v[0], v[1], v[2]); }
    void setVec4(GLuint p, const char* n, float x, float y, float z, float w) { glUniform4f(location(p, n), x, y, z, w); }
    void setMat3RowMajor(GLuint p, const char* n, const float* m) { glUniformMatrix3fv(location(p, n), 1, GL_TRUE, m); }

    void bindBuffer(GLuint binding, GLuint buffer)
    {
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, binding, buffer);
    }

    void dispatch1D(uint64_t count)
    {
        if (count == 0) return;
        Gpu::dispatch(static_cast<GLuint>((count + 255) / 256), 1, 1);
    }

    void storageBarrier()
    {
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }

    void clearBuffer(GLuint buffer, size_t offset, size_t bytes)
    {
        if (bytes == 0) return;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
        glClearBufferSubData(GL_SHADER_STORAGE_BUFFER, GL_R32UI, offset, bytes, GL_RED_INTEGER, GL_UNSIGNED_INT, nullptr);
    }

    void uploadBuffer(GLuint buffer, const void* data, size_t bytes, size_t offset = 0)
    {
        if (bytes == 0) return;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, offset, bytes, data);
    }

    template <typename T>
    std::vector<T> downloadBuffer(GLuint buffer, size_t count, size_t firstElement = 0)
    {
        std::vector<T> result(count);
        if (count == 0) return result;
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, firstElement * sizeof(T), count * sizeof(T), result.data());
        return result;
    }

    GLuint linkProgram(const std::vector<std::pair<GLenum, std::string>>& stages, const std::string& label)
    {
        GLuint program = glCreateProgram();
        std::vector<GLuint> shaders;
        bool ok = true;

        for (const auto& [type, source] : stages) {
            GLuint shader = glCreateShader(type);
            const char* text = source.c_str();
            glShaderSource(shader, 1, &text, nullptr);
            glCompileShader(shader);

            GLint status = 0;
            glGetShaderiv(shader, GL_COMPILE_STATUS, &status);
            if (!status) {
                GLint length = 0;
                glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &length);
                std::string log(std::max(length, 1), '\0');
                glGetShaderInfoLog(shader, length, nullptr, log.data());
                std::cout << "ERROR: compiling " << label << ":\n" << log << std::endl;
                ok = false;
            }
            glAttachShader(program, shader);
            shaders.push_back(shader);
        }

        if (ok) {
            glLinkProgram(program);
            GLint status = 0;
            glGetProgramiv(program, GL_LINK_STATUS, &status);
            if (!status) {
                GLint length = 0;
                glGetProgramiv(program, GL_INFO_LOG_LENGTH, &length);
                std::string log(std::max(length, 1), '\0');
                glGetProgramInfoLog(program, length, nullptr, log.data());
                std::cout << "ERROR: linking " << label << ":\n" << log << std::endl;
                ok = false;
            }
        }

        for (GLuint shader : shaders) glDeleteShader(shader);
        if (!ok) {
            glDeleteProgram(program);
            return 0;
        }
        return program;
    }

    double inverseSigmoid(double x)
    {
        return std::log(x / (1.0 - x));
    }

    constexpr double kShC0 = 0.28209479177387814;
}

GLuint compileGaussianShader(const std::string& name)
{
    const std::string folder = "Resources/Shaders/";
    std::string common = readText(folder + "GS_Common.glsl.txt");
    std::string body = readText(folder + name);
    if (common.empty() || body.empty()) {
        std::cout << "ERROR: missing shader " << folder << name << std::endl;
        return 0;
    }

    std::string source =
        "#version 430\n"
        "#extension GL_KHR_shader_subgroup_basic : require\n"
        "#extension GL_KHR_shader_subgroup_arithmetic : require\n"
        "#extension GL_KHR_shader_subgroup_ballot : require\n"
        "#extension GL_KHR_shader_subgroup_vote : require\n"
        + common + "\n" + body;

    const GLuint program = linkProgram({ { GL_COMPUTE_SHADER, Gpu::makeSliceable(source) } }, name);
    Gpu::forgetProgram(program);
    return program;
}

// ---------------------------------------------------------------------------
// GpuBuffer
// ---------------------------------------------------------------------------

void GpuBuffer::ensure(size_t bytes)
{
    bytes = std::max<size_t>(bytes, 16);
    if (id != 0 && bytes <= capacity) return;

    // Some room to grow, so small buffers are not reallocated all the time. Limited for the big
    // ones: half of a 700 MB buffer would be a lot of wasted video memory.
    const size_t room = std::min<size_t>(capacity / 2, 64 * 1024 * 1024);
    size_t newCapacity = std::max(bytes, capacity + room);
    if (id == 0) glGenBuffers(1, &id);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, id);
    glBufferData(GL_SHADER_STORAGE_BUFFER, newCapacity, nullptr, GL_DYNAMIC_COPY);   // GPU-written, GPU-read: keep in VRAM
    capacity = newCapacity;
}

void GpuBuffer::release()
{
    if (id != 0) glDeleteBuffers(1, &id);
    id = 0;
    capacity = 0;
}

// ---------------------------------------------------------------------------
// GaussianRasterizer
// ---------------------------------------------------------------------------

bool GaussianRasterizer::initialize()
{
    std::string reason;
    if (!Gpu::supportsSplatting(reason)) {
        std::cout << "3D Gaussian splatting is not available: " << reason << std::endl;
        return false;
    }

    preprocess = compileGaussianShader("GS_Preprocess.comp.txt");
    duplicate = compileGaussianShader("GS_Duplicate.comp.txt");
    scanBlocks = compileGaussianShader("GS_ScanBlocks.comp.txt");
    scanAdd = compileGaussianShader("GS_ScanAdd.comp.txt");
    radixHistogram = compileGaussianShader("GS_RadixHistogram.comp.txt");
    radixScatter = compileGaussianShader("GS_RadixScatter.comp.txt");
    tileRanges = compileGaussianShader("GS_TileRanges.comp.txt");
    renderForward = compileGaussianShader("GS_RenderForward.comp.txt");
    renderBackward = compileGaussianShader("GS_RenderBackward.comp.txt");
    backwardProjection = compileGaussianShader("GS_Backward.comp.txt");

    const char* vertex = R"(
        #version 430 core
        void main()
        {
            vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
            gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
        }
    )";
    const char* fragment = R"(
        #version 430 core
        layout(std430, binding = 0) readonly buffer ImageBuffer { float image[]; };
        layout(std430, binding = 1) readonly buffer TargetBuffer { uint targets[]; };
        uniform ivec2 uImageSize;
        uniform vec2 uWindow;
        uniform uint uTargetOffset;
        uniform int uShowTarget;
        out vec4 fragColor;
        void main()
        {
            float panels = uShowTarget != 0 ? 2.0 : 1.0;
            vec2 content = vec2(panels * float(uImageSize.x), float(uImageSize.y));
            float scale = min(uWindow.x / content.x, uWindow.y / content.y);
            vec2 origin = 0.5 * (uWindow - content * scale);
            vec2 topLeft = vec2(gl_FragCoord.x, uWindow.y - gl_FragCoord.y);
            vec2 rel = (topLeft - origin) / scale;
            if (rel.x < 0.0 || rel.y < 0.0 || rel.x >= content.x || rel.y >= content.y) {
                fragColor = vec4(0.06, 0.06, 0.07, 1.0);
                return;
            }
            int px = int(rel.x), py = int(rel.y);
            bool photo = px >= uImageSize.x;
            if (photo) px -= uImageSize.x;
            uint p = uint(py * uImageSize.x + px);
            vec3 c;
            if (photo) {
                uint v = targets[uTargetOffset + p];
                c = vec3(float(v & 255u), float((v >> 8) & 255u), float((v >> 16) & 255u)) / 255.0;
            }
            else {
                c = vec3(image[3u * p], image[3u * p + 1u], image[3u * p + 2u]);
            }
            fragColor = vec4(clamp(c, 0.0, 1.0), 1.0);
        }
    )";
    displayProgram = linkProgram({ { GL_VERTEX_SHADER, vertex }, { GL_FRAGMENT_SHADER, fragment } }, "Gaussian display");
    glGenVertexArrays(1, &displayVao);

    return preprocess && duplicate && scanBlocks && scanAdd && radixHistogram && radixScatter
        && tileRanges && renderForward && renderBackward && backwardProjection && displayProgram;
}

void GaussianRasterizer::release()
{
    for (GLuint* p : { &preprocess, &duplicate, &scanBlocks, &scanAdd, &radixHistogram, &radixScatter,
                       &tileRanges, &renderForward, &renderBackward, &backwardProjection, &displayProgram }) {
        if (*p) glDeleteProgram(*p);
        *p = 0;
    }
    if (displayVao) glDeleteVertexArrays(1, &displayVao);
    displayVao = 0;

    for (GpuBuffer* b : { &splats, &tileCounts, &keysA, &valuesA, &keysB, &valuesB, &histogram, &ranges,
                          &image, &finalT, &lastContributor, &grad2D }) {
        b->release();
    }
    for (GpuBuffer& b : scanSums) b.release();
}

void GaussianRasterizer::mark(const char* stage)
{
    if (!profiling) return;
    static auto last = std::chrono::steady_clock::now();
    glFinish();
    auto now = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(now - last).count();
    last = now;
    for (auto& entry : stageMs) {
        if (entry.first == stage) {
            entry.second += ms;
            return;
        }
    }
    stageMs.emplace_back(stage, ms);
}

void GaussianRasterizer::exclusiveScan(GLuint buffer, uint32_t count, int level)
{
    if (count == 0) return;
    if (level >= static_cast<int>(scanSums.size())) {
        std::cout << "ERROR: scan too deep" << std::endl;
        return;
    }

    uint32_t blocks = (count + 1023) / 1024;
    scanSums[level].ensure(static_cast<size_t>(blocks) * 4);

    glUseProgram(scanBlocks);
    setUint(scanBlocks, "uCount", count);
    bindBuffer(0, buffer);
    bindBuffer(1, scanSums[level].id);
    Gpu::dispatch(blocks, 1, 1);
    storageBarrier();

    if (blocks > 1) {
        exclusiveScan(scanSums[level].id, blocks, level + 1);

        glUseProgram(scanAdd);
        setUint(scanAdd, "uCount", count);
        bindBuffer(0, buffer);
        bindBuffer(1, scanSums[level].id);
        Gpu::dispatch(blocks, 1, 1);
        storageBarrier();
    }
}

void GaussianRasterizer::sortKeys(uint32_t count)
{
    uint32_t blocks = (count + 1023) / 1024;
    histogram.ensure(static_cast<size_t>(blocks) * 256 * 4);
    keysB.ensure(static_cast<size_t>(count) * 4);
    valuesB.ensure(static_cast<size_t>(count) * 4);

    for (uint32_t pass = 0; pass < 4; ++pass) {
        glUseProgram(radixHistogram);
        setUint(radixHistogram, "uCount", count);
        setUint(radixHistogram, "uShift", pass * 8);
        setUint(radixHistogram, "uNumBlocks", blocks);
        bindBuffer(0, keysA.id);
        bindBuffer(1, histogram.id);
        Gpu::dispatch(blocks, 1, 1);
        storageBarrier();

        exclusiveScan(histogram.id, blocks * 256);

        glUseProgram(radixScatter);
        setUint(radixScatter, "uCount", count);
        setUint(radixScatter, "uShift", pass * 8);
        setUint(radixScatter, "uNumBlocks", blocks);
        bindBuffer(0, keysA.id);
        bindBuffer(1, valuesA.id);
        bindBuffer(2, keysB.id);
        bindBuffer(3, valuesB.id);
        bindBuffer(4, histogram.id);
        Gpu::dispatch(blocks, 1, 1);
        storageBarrier();

        std::swap(keysA, keysB);
        std::swap(valuesA, valuesB);
    }
}

void GaussianRasterizer::setCameraUniforms(GLuint program, uint32_t count, const GaussianCamera& camera, int shDegree)
{
    const float* R = camera.R;
    const float* t = camera.t;
    float centre[3] = {
        -(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]),
        -(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]),
        -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2]),
    };

    setUint(program, "uCount", count);
    setMat3RowMajor(program, "uR", R);
    setVec3(program, "uT", t);
    setVec3(program, "uCamPos", centre);
    setVec4(program, "uIntrinsics", camera.fx, camera.fy, camera.cx, camera.cy);
    setIvec2(program, "uTileGrid", tilesX, tilesY);
    setVec2(program, "uTanFov", 0.5f * camera.width / camera.fx, 0.5f * camera.height / camera.fy);
    setIvec2(program, "uImageSize", camera.width, camera.height);
    setFloat(program, "uNear", nearPlane);
    setInt(program, "uShDegree", shDegree);
    setFloat(program, "uRadiusSigma", radiusSigma);
}

void GaussianRasterizer::forward(GLuint params, uint32_t count, const GaussianCamera& camera, int shDegree, const float background[3])
{
    width = camera.width;
    height = camera.height;
    tilesX = (width + 15) / 16;
    tilesY = (height + 15) / 16;
    uint32_t tiles = static_cast<uint32_t>(tilesX * tilesY);

    uint32_t tileBits = 1;
    while ((1u << tileBits) < tiles) ++tileBits;
    depthBits = 32 - tileBits;

    size_t pixels = static_cast<size_t>(width) * height;
    image.ensure(pixels * 3 * 4);
    finalT.ensure(pixels * 4);
    lastContributor.ensure(pixels * 4);
    ranges.ensure(static_cast<size_t>(tiles) * 8);
    splats.ensure(static_cast<size_t>(count) * 64);
    tileCounts.ensure((static_cast<size_t>(count) + 1) * 4);

    lastListSize = 0;
    if (count > 0) {
        clearBuffer(tileCounts.id, static_cast<size_t>(count) * 4, 4);

        glUseProgram(preprocess);
        setCameraUniforms(preprocess, count, camera, shDegree);
        bindBuffer(0, params);
        bindBuffer(1, splats.id);
        bindBuffer(2, tileCounts.id);
        dispatch1D(count);
        storageBarrier();

        mark("preprocess");
        exclusiveScan(tileCounts.id, count + 1);
        lastListSize = downloadBuffer<uint32_t>(tileCounts.id, 1, count)[0];
        mark("scan + readback");
    }

    clearBuffer(ranges.id, 0, static_cast<size_t>(tiles) * 8);

    if (lastListSize > 0) {
        keysA.ensure(static_cast<size_t>(lastListSize) * 4);
        valuesA.ensure(static_cast<size_t>(lastListSize) * 4);

        glUseProgram(duplicate);
        setUint(duplicate, "uCount", count);
        setInt(duplicate, "uTilesX", tilesX);
        setUint(duplicate, "uDepthBits", depthBits);
        setFloat(duplicate, "uNear", nearPlane);
        setFloat(duplicate, "uLogRange", std::log(farPlane / nearPlane));
        bindBuffer(0, splats.id);
        bindBuffer(1, tileCounts.id);
        bindBuffer(2, keysA.id);
        bindBuffer(3, valuesA.id);
        dispatch1D(count);
        storageBarrier();

        mark("duplicate");
        sortKeys(lastListSize);
        mark("sort");

        glUseProgram(tileRanges);
        setUint(tileRanges, "uCount", lastListSize);
        setUint(tileRanges, "uDepthBits", depthBits);
        bindBuffer(0, keysA.id);
        bindBuffer(1, ranges.id);
        dispatch1D(lastListSize);
        storageBarrier();
    }
    else {
        valuesA.ensure(16);
    }

    glUseProgram(renderForward);
    setIvec2(renderForward, "uImageSize", width, height);
    setInt(renderForward, "uTilesX", tilesX);
    setVec3(renderForward, "uBackground", background);
    setFloat(renderForward, "uMinAlpha", minAlpha);
    bindBuffer(0, ranges.id);
    bindBuffer(1, valuesA.id);
    bindBuffer(2, splats.id);
    bindBuffer(3, image.id);
    bindBuffer(4, finalT.id);
    bindBuffer(5, lastContributor.id);
    Gpu::dispatch(tilesX, tilesY, 1);
    storageBarrier();
    mark("render forward");
}

void GaussianRasterizer::backward(GLuint params, uint32_t count, const GaussianCamera& camera, int shDegree, const float background[3],
    GLuint gradImage, GLuint gradParams, GLuint stats)
{
    if (count == 0) return;

    grad2D.ensure(static_cast<size_t>(count) * 10 * 4);
    clearBuffer(grad2D.id, 0, static_cast<size_t>(count) * 10 * 4);

    glUseProgram(renderBackward);
    setIvec2(renderBackward, "uImageSize", width, height);
    setInt(renderBackward, "uTilesX", tilesX);
    setVec3(renderBackward, "uBackground", background);
    setFloat(renderBackward, "uMinAlpha", minAlpha);
    bindBuffer(0, ranges.id);
    bindBuffer(1, valuesA.id);
    bindBuffer(2, splats.id);
    bindBuffer(3, gradImage);
    bindBuffer(4, finalT.id);
    bindBuffer(5, lastContributor.id);
    bindBuffer(6, grad2D.id);
    Gpu::dispatch(tilesX, tilesY, 1);
    storageBarrier();
    mark("render backward");

    glUseProgram(backwardProjection);
    setCameraUniforms(backwardProjection, count, camera, shDegree);
    setInt(backwardProjection, "uAccumulateStats", stats != 0 ? 1 : 0);
    bindBuffer(0, params);
    bindBuffer(1, splats.id);
    bindBuffer(2, grad2D.id);
    bindBuffer(3, gradParams);
    bindBuffer(4, stats != 0 ? stats : grad2D.id);
    dispatch1D(count);
    storageBarrier();
    mark("projection backward");
}

void GaussianRasterizer::present(int framebufferWidth, int framebufferHeight, GLuint targets, uint32_t targetOffset)
{
    if (width == 0 || height == 0 || framebufferWidth == 0 || framebufferHeight == 0) return;

    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    glViewport(0, 0, framebufferWidth, framebufferHeight);
    glDisable(GL_DEPTH_TEST);
    glUseProgram(displayProgram);
    setIvec2(displayProgram, "uImageSize", width, height);
    setVec2(displayProgram, "uWindow", static_cast<float>(framebufferWidth), static_cast<float>(framebufferHeight));
    setUint(displayProgram, "uTargetOffset", targetOffset);
    setInt(displayProgram, "uShowTarget", targets != 0 ? 1 : 0);
    bindBuffer(0, image.id);
    bindBuffer(1, targets != 0 ? targets : image.id);
    glBindVertexArray(displayVao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glBindVertexArray(0);
    glEnable(GL_DEPTH_TEST);
}

// ---------------------------------------------------------------------------
// PLY
// ---------------------------------------------------------------------------

bool saveGaussianPly(const std::string& path, const std::vector<float>& params, size_t count)
{
    std::ofstream file(path, std::ios::binary);
    if (!file) return false;

    file << "ply\nformat binary_little_endian 1.0\nelement vertex " << count << "\n";
    for (const char* name : { "x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2" }) {
        file << "property float " << name << "\n";
    }
    for (int i = 0; i < 45; ++i) file << "property float f_rest_" << i << "\n";
    file << "property float opacity\n";
    for (int i = 0; i < 3; ++i) file << "property float scale_" << i << "\n";
    for (int i = 0; i < 4; ++i) file << "property float rot_" << i << "\n";
    file << "end_header\n";

    std::vector<float> row(62);
    for (size_t g = 0; g < count; ++g) {
        const float* p = &params[g * kGaussianStride];
        row[0] = p[0]; row[1] = p[1]; row[2] = p[2];
        row[3] = row[4] = row[5] = 0.0f;
        row[6] = p[11]; row[7] = p[12]; row[8] = p[13];
        // f_rest is channel-major: f_rest_{c * 15 + k - 1} = SH coefficient k, channel c.
        for (int c = 0; c < 3; ++c) {
            for (int k = 1; k < 16; ++k) row[9 + c * 15 + (k - 1)] = p[11 + 3 * k + c];
        }
        row[54] = p[10];
        row[55] = p[3]; row[56] = p[4]; row[57] = p[5];
        row[58] = p[6]; row[59] = p[7]; row[60] = p[8]; row[61] = p[9];
        file.write(reinterpret_cast<const char*>(row.data()), row.size() * sizeof(float));
    }
    return static_cast<bool>(file);
}

bool loadGaussianPly(const std::string& path, std::vector<float>& params, size_t& count)
{
    std::ifstream file(path, std::ios::binary);
    if (!file) return false;

    std::string line;
    std::vector<std::string> properties;
    count = 0;
    bool binary = false;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream tokens(line);
        std::string word;
        tokens >> word;
        if (word == "format") {
            std::string format;
            tokens >> format;
            binary = format == "binary_little_endian";
        }
        else if (word == "element") {
            std::string element;
            tokens >> element;
            if (element == "vertex") tokens >> count;
        }
        else if (word == "property") {
            std::string type, name;
            tokens >> type >> name;
            if (type != "float") return false;
            properties.push_back(name);
        }
        else if (word == "end_header") {
            break;
        }
    }
    if (!binary || count == 0) return false;

    auto index = [&](const std::string& name) -> int {
        auto it = std::find(properties.begin(), properties.end(), name);
        return it == properties.end() ? -1 : static_cast<int>(it - properties.begin());
    };

    std::vector<int> source(kGaussianStride, -1);
    const char* basic[] = { "x", "y", "z" };
    for (int i = 0; i < 3; ++i) source[i] = index(basic[i]);
    for (int i = 0; i < 3; ++i) source[3 + i] = index("scale_" + std::to_string(i));
    for (int i = 0; i < 4; ++i) source[6 + i] = index("rot_" + std::to_string(i));
    source[10] = index("opacity");
    for (int c = 0; c < 3; ++c) source[11 + c] = index("f_dc_" + std::to_string(c));
    for (int c = 0; c < 3; ++c) {
        for (int k = 1; k < 16; ++k) source[11 + 3 * k + c] = index("f_rest_" + std::to_string(c * 15 + k - 1));
    }
    for (int i = 0; i < 14; ++i) {
        if (source[i] < 0) return false;   // SH rest may be missing (lower degree)
    }

    std::vector<float> row(properties.size());
    params.assign(count * kGaussianStride, 0.0f);
    for (size_t g = 0; g < count; ++g) {
        file.read(reinterpret_cast<char*>(row.data()), row.size() * sizeof(float));
        if (!file) return false;
        for (int k = 0; k < kGaussianStride; ++k) {
            if (source[k] >= 0) params[g * kGaussianStride + k] = row[source[k]];
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Loss: (1 - lambda) L1 + lambda (1 - SSIM)
// ---------------------------------------------------------------------------

namespace
{
    class GpuLoss
    {
    public:
        GpuLoss() = default;
        ~GpuLoss() { release(); }
        GpuLoss(const GpuLoss&) = delete;
        GpuLoss& operator=(const GpuLoss&) = delete;

        bool initialize()
        {
            blurH = compileGaussianShader("GS_SsimBlurH.comp.txt");
            blurV = compileGaussianShader("GS_SsimBlurV.comp.txt");
            gradH = compileGaussianShader("GS_SsimGradH.comp.txt");
            gradV = compileGaussianShader("GS_SsimGradV.comp.txt");
            return blurH && blurV && gradH && gradV;
        }

        void release()
        {
            for (GLuint* p : { &blurH, &blurV, &gradH, &gradV }) {
                if (*p) glDeleteProgram(*p);
                *p = 0;
            }
            for (GpuBuffer* b : { &stats, &partials, &blurred, &ssimMap, &l1Map, &gradImage }) b->release();
        }

        // Writes dL/dimage into gradImage().
        void compute(GLuint image, GLuint targets, uint32_t targetOffset, int width, int height, float lambda)
        {
            size_t n = static_cast<size_t>(width) * height;
            stats.ensure(n * 15 * 4);
            partials.ensure(n * 9 * 4);
            blurred.ensure(n * 9 * 4);
            ssimMap.ensure(n * 4);
            l1Map.ensure(n * 4);
            gradImage.ensure(n * 3 * 4);

            GLuint gx = (width + 15) / 16, gy = (height + 15) / 16;
            double perElement = 1.0 / (3.0 * static_cast<double>(n));

            glUseProgram(blurH);
            setIvec2(blurH, "uSize", width, height);
            setUint(blurH, "uTargetOffset", targetOffset);
            bindBuffer(0, image);
            bindBuffer(1, targets);
            bindBuffer(2, stats.id);
            Gpu::dispatch(gx, gy, 1);
            storageBarrier();

            glUseProgram(blurV);
            setIvec2(blurV, "uSize", width, height);
            setFloat(blurV, "uScale", static_cast<float>(-lambda * perElement));
            bindBuffer(2, stats.id);
            bindBuffer(3, partials.id);
            bindBuffer(4, ssimMap.id);
            Gpu::dispatch(gx, gy, 1);
            storageBarrier();

            glUseProgram(gradH);
            setIvec2(gradH, "uSize", width, height);
            bindBuffer(3, partials.id);
            bindBuffer(5, blurred.id);
            Gpu::dispatch(gx, gy, 1);
            storageBarrier();

            glUseProgram(gradV);
            setIvec2(gradV, "uSize", width, height);
            setUint(gradV, "uTargetOffset", targetOffset);
            setFloat(gradV, "uL1Scale", static_cast<float>((1.0 - lambda) * perElement));
            bindBuffer(0, image);
            bindBuffer(1, targets);
            bindBuffer(5, blurred.id);
            bindBuffer(6, gradImage.id);
            bindBuffer(7, l1Map.id);
            Gpu::dispatch(gx, gy, 1);
            storageBarrier();
        }

        GLuint gradient() const { return gradImage.id; }

        // Mean L1 and SSIM of the last compute() (reads back two maps).
        void readMeans(size_t pixels, double& l1, double& ssim)
        {
            std::vector<float> a = downloadBuffer<float>(l1Map.id, pixels);
            std::vector<float> b = downloadBuffer<float>(ssimMap.id, pixels);
            l1 = std::accumulate(a.begin(), a.end(), 0.0) / pixels;
            ssim = std::accumulate(b.begin(), b.end(), 0.0) / pixels;
        }

    private:
        GLuint blurH = 0, blurV = 0, gradH = 0, gradV = 0;
        GpuBuffer stats, partials, blurred, ssimMap, l1Map, gradImage;
    };

    // CPU reference of the same loss, in double precision (for checks and
    // evaluation). Images are 3 floats per pixel.
    void cpuLoss(const float* image, const float* target, int width, int height, double& l1, double& ssim)
    {
        static const double w[11] = { 0.0010284, 0.0075988, 0.0360008, 0.1093607, 0.2130055, 0.2660117,
                                      0.2130055, 0.1093607, 0.0360008, 0.0075988, 0.0010284 };
        size_t n = static_cast<size_t>(width) * height;
        l1 = 0.0;
        ssim = 0.0;

        std::vector<double> maps(n * 5), tmp(n * 5);
        for (int c = 0; c < 3; ++c) {
            for (size_t p = 0; p < n; ++p) {
                double a = image[3 * p + c], b = target[3 * p + c];
                l1 += std::abs(a - b);
                maps[p] = a; maps[n + p] = b; maps[2 * n + p] = a * a; maps[3 * n + p] = b * b; maps[4 * n + p] = a * b;
            }
            for (int m = 0; m < 5; ++m) {
                for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
                    double s = 0.0;
                    for (int k = 0; k < 11; ++k) {
                        int xx = x + k - 5;
                        if (xx >= 0 && xx < width) s += w[k] * maps[m * n + y * width + xx];
                    }
                    tmp[m * n + y * width + x] = s;
                }
                for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
                    double s = 0.0;
                    for (int k = 0; k < 11; ++k) {
                        int yy = y + k - 5;
                        if (yy >= 0 && yy < height) s += w[k] * tmp[m * n + yy * width + x];
                    }
                    maps[m * n + y * width + x] = s;
                }
            }
            for (size_t p = 0; p < n; ++p) {
                double mx = maps[p], my = maps[n + p];
                double sxx = maps[2 * n + p] - mx * mx, syy = maps[3 * n + p] - my * my, sxy = maps[4 * n + p] - mx * my;
                ssim += ((2 * mx * my + 1e-4) * (2 * sxy + 9e-4)) / ((mx * mx + my * my + 1e-4) * (sxx + syy + 9e-4));
            }
        }
        l1 /= 3.0 * n;
        ssim /= 3.0 * n;
    }
}

// ---------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------

namespace
{
    struct TrainingConfig
    {
        int iterations = 30000;
        int maxLongSide = 1600;          // photos are scaled down so their longer side fits
        int testEvery = 8;               // every 8th registered camera is held out for evaluation
        float lambdaDssim = 0.2f;

        float positionLrInit = 0.00016f; // times the scene extent
        float positionLrFinal = 0.0000016f;
        float scaleLr = 0.005f;
        float rotationLr = 0.001f;
        float opacityLr = 0.025f;
        float featureLr = 0.0025f;       // SH degree 0; higher degrees use featureLr / 20

        int shDegreeInterval = 1000;
        int maxShDegree = 3;

        int densifyFrom = 500;
        int densifyUntil = 15000;
        int densifyInterval = 100;
        int opacityResetInterval = 3000;
        float densifyGradThreshold = 0.0002f;
        float percentDense = 0.01f;
        float minOpacity = 0.005f;
        uint32_t maxGaussians = 3000000;

        // Background Gaussians, placed along the rays of random training-photo
        // pixels 1.5x to 10x the camera-ring radius away and coloured by that
        // pixel. The sparse points cover the subject only; these give the
        // out-of-focus background somewhere to live, instead of floaters in
        // front of the cameras. GS_BACKGROUND=0 turns them off.
        int backgroundPoints = 100000;

        int logInterval = 100;
        int previewInterval = 20;
        std::vector<int> saveIterations = { 7000 };
    };

    struct TrainingView
    {
        std::string name;
        GaussianCamera camera;
        uint32_t targetOffset = 0;         // training views: first pixel in the target buffer
        std::vector<float> photo;          // test views: 3 floats per pixel
    };

    std::string findImage(const std::string& stem)
    {
        if (!fs::exists(Settings::imageFolder)) return {};
        for (const auto& entry : fs::directory_iterator(Settings::imageFolder)) {
            if (!entry.is_regular_file()) continue;
            if (entry.path().stem().string() == stem) return entry.path().string();
        }
        return {};
    }

    // Loads a photo and area-averages it down so its longer side is at most
    // maxLongSide. Every photo keeps its own size and shape.
    bool loadPhoto(const std::string& path, int maxLongSide, int& width, int& height, std::vector<float>& rgb)
    {
        int w = 0, h = 0, channels = 0;
        unsigned char* data = stbi_load(path.c_str(), &w, &h, &channels, 4);
        if (!data) return false;

        const double scale = std::min(1.0, static_cast<double>(maxLongSide) / std::max(w, h));
        width = std::max(1, static_cast<int>(std::lround(w * scale)));
        height = std::max(1, static_cast<int>(std::lround(h * scale)));

        const size_t pixels = static_cast<size_t>(width) * height;
        std::vector<unsigned char> small;
        const unsigned char* source = data;
        if (width != w || height != h) {
            small.resize(pixels * 4);
            Function::resizeAreaRGBA(data, { w, h }, small.data(), { width, height });
            source = small.data();
        }

        rgb.resize(pixels * 3);
        for (size_t p = 0; p < pixels; ++p) {
            for (int k = 0; k < 3; ++k) rgb[3 * p + k] = source[4 * p + k] / 255.0f;
        }
        stbi_image_free(data);
        return true;
    }

    std::vector<uint32_t> packRgba(const std::vector<float>& rgb)
    {
        std::vector<uint32_t> packed(rgb.size() / 3);
        for (size_t p = 0; p < packed.size(); ++p) {
            uint32_t r = static_cast<uint32_t>(std::clamp(rgb[3 * p] * 255.0f + 0.5f, 0.0f, 255.0f));
            uint32_t g = static_cast<uint32_t>(std::clamp(rgb[3 * p + 1] * 255.0f + 0.5f, 0.0f, 255.0f));
            uint32_t b = static_cast<uint32_t>(std::clamp(rgb[3 * p + 2] * 255.0f + 0.5f, 0.0f, 255.0f));
            packed[p] = r | (g << 8) | (b << 16) | (255u << 24);
        }
        return packed;
    }

    double psnr(const float* image, const float* target, size_t values)
    {
        double mse = 0.0;
        for (size_t i = 0; i < values; ++i) {
            double d = std::clamp(static_cast<double>(image[i]), 0.0, 1.0) - target[i];
            mse += d * d;
        }
        mse /= static_cast<double>(values);
        return mse > 0.0 ? 10.0 * std::log10(1.0 / mse) : 99.0;
    }

    bool savePng(const std::string& path, const std::vector<std::vector<float>>& panels, int width, int height)
    {
        int columns = static_cast<int>(panels.size());
        std::vector<unsigned char> pixels(static_cast<size_t>(width) * columns * height * 3);
        for (int c = 0; c < columns; ++c) {
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    for (int k = 0; k < 3; ++k) {
                        float v = std::clamp(panels[c][(static_cast<size_t>(y) * width + x) * 3 + k], 0.0f, 1.0f);
                        pixels[(static_cast<size_t>(y) * width * columns + c * width + x) * 3 + k] =
                            static_cast<unsigned char>(v * 255.0f + 0.5f);
                    }
                }
            }
        }
        return stbi_write_png(path.c_str(), width * columns, height, 3, pixels.data(), width * columns * 3) != 0;
    }

    class Trainer
    {
    public:
        Trainer(GLFWwindow* window, const TrainingConfig& config) : window(window), config(config) {}

        // The buffers, rasterizer and loss free themselves.
        ~Trainer()
        {
            for (GLuint p : { adamProgram, densifyCountProgram, densifyScatterProgram, resetOpacityProgram }) {
                if (p) glDeleteProgram(p);
            }
        }
        Trainer(const Trainer&) = delete;
        Trainer& operator=(const Trainer&) = delete;

        void setProfiling(bool enabled) { rasterizer.profiling = enabled; }

        bool run()
        {
            adamProgram = compileGaussianShader("GS_Adam.comp.txt");
            densifyCountProgram = compileGaussianShader("GS_DensifyCount.comp.txt");
            densifyScatterProgram = compileGaussianShader("GS_DensifyScatter.comp.txt");
            resetOpacityProgram = compileGaussianShader("GS_ResetOpacity.comp.txt");

            if (!rasterizer.initialize() || !loss.initialize()
                || !adamProgram || !densifyCountProgram || !densifyScatterProgram || !resetOpacityProgram) {
                std::cout << "ERROR: Gaussian splatting could not start (see the message above)" << std::endl;
                return false;
            }
            if (!loadScene()) return false;
            initializeGaussians();
            train();
            evaluate(config.iterations);
            save(config.iterations);
            return true;
        }

    private:
        GLFWwindow* window;
        TrainingConfig config;
        GaussianRasterizer rasterizer;
        GpuLoss loss;
        GLuint adamProgram = 0, densifyCountProgram = 0, densifyScatterProgram = 0, resetOpacityProgram = 0;

        std::vector<TrainingView> trainViews, testViews;
        std::vector<float> initialPoints;   // xyz rgb
        std::vector<float> backgroundSeeds; // per seed: xyz, rgb, world size of one training pixel there
        ObjectRegion objectRegion;
        float extent = 1.0f;
        float cameraCentroid[3] = {};
        float cameraRadius = 1.0f;
        fs::path outputFolder = Settings::gaussianFolder;
        std::ofstream log;

        GpuBuffer params, moments, variances, paramsNext, momentsNext, variancesNext;
        GpuBuffer grads, stats, densifyCounts, actions, targets;

        // Small graphics cards (see planMemory): the photos stay in RAM and are sent one at a
        // time, and buffers are freed as soon as a step is done with them. Same result, less VRAM.
        bool saveMemory = false;
        std::vector<uint32_t> hostTargets;
        uint32_t count = 0;
        float background[3] = { 0.0f, 0.0f, 0.0f };
        bool stopRequested = false;

        bool loadScene()
        {
            const char* candidates[] = { Settings::sparseFolder, Settings::bundleAdjustmentFolder, Settings::triangulationFolder };
            SparseModel model;
            std::string modelPath;
            for (const char* folder : candidates) {
                std::string path = (fs::path(folder) / "sparse.bin").string();
                if (fs::exists(path) && loadSparseModel(path, model)) {
                    modelPath = path;
                    break;
                }
            }
            if (modelPath.empty()) {
                std::cout << "ERROR: no sparse model found; run mode 8 (or 6 and 7) first" << std::endl;
                return false;
            }
            std::cout << "Sparse model: " << modelPath << " (" << model.points.size() << " points)" << std::endl;

            std::vector<int> registered;
            for (int i = 0; i < static_cast<int>(model.cameras.size()); ++i) {
                if (model.cameras[i].registered) registered.push_back(i);
            }
            if (registered.size() < 2) {
                std::cout << "ERROR: fewer than 2 registered cameras" << std::endl;
                return false;
            }

            // Decode the photos in parallel.
            struct Loaded { bool ok = false; int w = 0, h = 0; std::vector<float> rgb; };
            std::vector<Loaded> loaded(registered.size());
            std::atomic<size_t> next{ 0 };
            unsigned threads = std::max(1u, std::min(6u, std::thread::hardware_concurrency()));
            std::vector<std::thread> workers;
            for (unsigned k = 0; k < threads; ++k) {
                workers.emplace_back([&]() {
                    for (size_t i = next++; i < registered.size(); i = next++) {
                        std::string path = findImage(model.cameras[registered[i]].name);
                        Loaded& l = loaded[i];
                        l.ok = !path.empty() && loadPhoto(path, config.maxLongSide, l.w, l.h, l.rgb);
                    }
                });
            }
            for (std::thread& w : workers) w.join();

            std::vector<uint32_t> packedTargets;
            int smallest[2] = {}, largest[2] = {};
            std::vector<float> centres;
            std::vector<size_t> trainLoaded;   // index into loaded[] per training view
            for (size_t k = 0; k < registered.size(); ++k) {
                const SparseCamera& c = model.cameras[registered[k]];
                Loaded& l = loaded[k];
                if (!l.ok) {
                    std::cout << "WARNING: skipping " << c.name << " (photo missing or unreadable)" << std::endl;
                    continue;
                }

                if (largest[0] == 0 || l.w * l.h < smallest[0] * smallest[1]) { smallest[0] = l.w; smallest[1] = l.h; }
                if (l.w * l.h > largest[0] * largest[1]) { largest[0] = l.w; largest[1] = l.h; }

                // Network pixels -> training pixels (pixel edges scale linearly).
                double networkWidth = 2.0 * (c.cx + 0.5), networkHeight = 2.0 * (c.cy + 0.5);
                double sx = l.w / networkWidth, sy = l.h / networkHeight;

                TrainingView view;
                view.name = c.name;
                std::copy(c.R, c.R + 9, view.camera.R);
                std::copy(c.t, c.t + 3, view.camera.t);
                view.camera.fx = static_cast<float>(c.fx * sx);
                view.camera.fy = static_cast<float>(c.fy * sy);
                view.camera.cx = static_cast<float>((c.cx + 0.5) * sx - 0.5);
                view.camera.cy = static_cast<float>((c.cy + 0.5) * sy - 0.5);
                view.camera.width = l.w;
                view.camera.height = l.h;

                bool test = config.testEvery > 0 && (k % config.testEvery) == 0;
                if (test) {
                    view.photo = std::move(l.rgb);
                    testViews.push_back(std::move(view));
                }
                else {
                    view.targetOffset = static_cast<uint32_t>(packedTargets.size());
                    trainLoaded.push_back(k);
                    std::vector<uint32_t> packed = packRgba(l.rgb);
                    packedTargets.insert(packedTargets.end(), packed.begin(), packed.end());
                    const float* R = c.R;
                    centres.push_back(-(R[0] * c.t[0] + R[3] * c.t[1] + R[6] * c.t[2]));
                    centres.push_back(-(R[1] * c.t[0] + R[4] * c.t[1] + R[7] * c.t[2]));
                    centres.push_back(-(R[2] * c.t[0] + R[5] * c.t[1] + R[8] * c.t[2]));
                    trainViews.push_back(std::move(view));
                }
            }
            if (trainViews.empty()) {
                std::cout << "ERROR: no training photos" << std::endl;
                return false;
            }

            std::cout << "Training resolution " << largest[0] << " x " << largest[1];
            if (smallest[0] != largest[0] || smallest[1] != largest[1]) {
                std::cout << " (smallest photo " << smallest[0] << " x " << smallest[1] << ")";
            }
            std::cout << std::endl;

            planMemory(packedTargets.size() * 4, static_cast<size_t>(largest[0]) * largest[1]);
            if (saveMemory) {
                hostTargets = std::move(packedTargets);
            }
            else {
                targets.ensure(packedTargets.size() * 4);
                uploadBuffer(targets.id, packedTargets.data(), packedTargets.size() * 4);
            }

            // Scene extent as in the reference: 1.1 x the largest camera distance from their centroid.
            double mean[3] = {};
            size_t n = centres.size() / 3;
            for (size_t i = 0; i < n; ++i) for (int k = 0; k < 3; ++k) mean[k] += centres[3 * i + k] / n;
            double radius = 0.0;
            for (size_t i = 0; i < n; ++i) {
                double d = 0.0;
                for (int k = 0; k < 3; ++k) d += (centres[3 * i + k] - mean[k]) * (centres[3 * i + k] - mean[k]);
                radius = std::max(radius, std::sqrt(d));
            }
            extent = static_cast<float>(std::max(radius * 1.1, 1e-3));
            for (int k = 0; k < 3; ++k) cameraCentroid[k] = static_cast<float>(mean[k]);
            cameraRadius = static_cast<float>(std::max(radius, 1e-3));
            rasterizer.nearPlane = 0.01f * extent;
            rasterizer.farPlane = 1000.0f * extent;

            for (const SparsePoint& p : model.points) {
                initialPoints.insert(initialPoints.end(), { p.x, p.y, p.z, p.r / 255.0f, p.g / 255.0f, p.b / 255.0f });
            }

            if (!estimateObjectRegion(model, objectRegion, true)) {
                std::cout << "WARNING: could not find the object region; no object-only export" << std::endl;
            }

            // Background seeds: points along the rays of real photo pixels, far behind the
            // subject (1.5x to 10x the camera-ring radius from the camera centroid), coloured
            // by that pixel. Only places some camera actually sees get a Gaussian; random
            // directions would leave most of them unseen, untrained and randomly coloured.
            if (config.backgroundPoints > 0) {
                std::mt19937 rng(2024);
                std::uniform_real_distribution<double> unit(0.0, 1.0);
                const double r0 = 1.5 * cameraRadius, r1 = 10.0 * cameraRadius;
                for (int b = 0; b < config.backgroundPoints; ++b) {
                    size_t v = std::min(trainViews.size() - 1, static_cast<size_t>(unit(rng) * trainViews.size()));
                    const GaussianCamera& cam = trainViews[v].camera;
                    const std::vector<float>& rgb = loaded[trainLoaded[v]].rgb;
                    int px = std::min(cam.width - 1, static_cast<int>(unit(rng) * cam.width));
                    int py = std::min(cam.height - 1, static_cast<int>(unit(rng) * cam.height));
                    double dc[3] = { (px - cam.cx) / cam.fx, (py - cam.cy) / cam.fy, 1.0 };
                    double d[3], C[3];
                    for (int k = 0; k < 3; ++k) {
                        d[k] = cam.R[0 * 3 + k] * dc[0] + cam.R[1 * 3 + k] * dc[1] + cam.R[2 * 3 + k] * dc[2];
                        C[k] = -(cam.R[0 * 3 + k] * cam.t[0] + cam.R[1 * 3 + k] * cam.t[1] + cam.R[2 * 3 + k] * cam.t[2]);
                    }
                    double len = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                    for (double& x : d) x /= len;
                    // Distance s along the ray where the point is r from the centroid
                    // (positive root; the camera is inside that sphere).
                    double r = r0 * std::pow(r1 / r0, unit(rng));
                    double o[3] = { C[0] - cameraCentroid[0], C[1] - cameraCentroid[1], C[2] - cameraCentroid[2] };
                    double bq = o[0] * d[0] + o[1] * d[1] + o[2] * d[2];
                    double cq = o[0] * o[0] + o[1] * o[1] + o[2] * o[2] - r * r;
                    double s = -bq + std::sqrt(std::max(0.0, bq * bq - cq));
                    const float* colour = &rgb[(static_cast<size_t>(py) * cam.width + px) * 3];
                    backgroundSeeds.insert(backgroundSeeds.end(), {
                        static_cast<float>(C[0] + s * d[0]), static_cast<float>(C[1] + s * d[1]), static_cast<float>(C[2] + s * d[2]),
                        colour[0], colour[1], colour[2], static_cast<float>(s / cam.fx) });
                }
            }

            std::cout << "Views: " << trainViews.size() << " training, " << testViews.size() << " held out; scene extent "
                << extent << std::endl;
            return true;
        }

        void initializeGaussians()
        {
            count = static_cast<uint32_t>(initialPoints.size() / 6);
            std::vector<float> host(static_cast<size_t>(count) * kGaussianStride, 0.0f);

            // Scale from the mean squared distance to the 3 nearest neighbours.
            for (uint32_t i = 0; i < count; ++i) {
                const float* a = &initialPoints[6 * i];
                double best[3] = { 1e30, 1e30, 1e30 };
                for (uint32_t j = 0; j < count; ++j) {
                    if (j == i) continue;
                    const float* b = &initialPoints[6 * j];
                    double d = (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]);
                    if (d < best[2]) {
                        best[2] = d;
                        if (best[2] < best[1]) std::swap(best[1], best[2]);
                        if (best[1] < best[0]) std::swap(best[0], best[1]);
                    }
                }
                double meanSq = (best[0] + best[1] + best[2]) / 3.0;
                float logScale = static_cast<float>(std::log(std::sqrt(std::max(meanSq, 1e-7))));

                float* p = &host[static_cast<size_t>(i) * kGaussianStride];
                p[0] = a[0]; p[1] = a[1]; p[2] = a[2];
                p[3] = p[4] = p[5] = logScale;
                p[6] = 1.0f;
                p[10] = static_cast<float>(inverseSigmoid(0.1));
                for (int c = 0; c < 3; ++c) p[11 + c] = static_cast<float>((a[3 + c] - 0.5) / kShC0);
            }

            uint32_t sparseCount = count;
            // Background seeds (see loadScene): coloured by their photo pixel, about 20 pixels wide.
            const size_t seeds = backgroundSeeds.size() / 7;
            for (size_t b = 0; b < seeds; ++b) {
                const float* s = &backgroundSeeds[7 * b];
                std::vector<float> g(kGaussianStride, 0.0f);
                g[0] = s[0]; g[1] = s[1]; g[2] = s[2];
                g[3] = g[4] = g[5] = static_cast<float>(std::log(std::max(20.0 * s[6], 1e-7)));
                g[6] = 1.0f;
                g[10] = static_cast<float>(inverseSigmoid(0.1));
                for (int c = 0; c < 3; ++c) g[11 + c] = static_cast<float>((s[3 + c] - 0.5) / kShC0);
                host.insert(host.end(), g.begin(), g.end());
            }
            count += static_cast<uint32_t>(seeds);

            size_t bytes = host.size() * 4;
            for (GpuBuffer* b : { &params, &moments, &variances }) b->ensure(bytes);
            uploadBuffer(params.id, host.data(), bytes);
            clearBuffer(moments.id, 0, bytes);
            clearBuffer(variances.id, 0, bytes);
            resizePerGaussian();
            std::cout << "Initialised " << count << " Gaussians: " << sparseCount << " from the sparse points, "
                << (count - sparseCount) << " in the background shell" << std::endl;
        }

        // Chooses between the fast memory layout and the small one, from the free video memory.
        void planMemory(size_t photoBytes, size_t pixels)
        {
            const double GB = 1024.0 * 1024.0 * 1024.0;
            const double gaussians = config.maxGaussians;
            const double parameterBytes = kGaussianStride * 4.0;

            // Per pixel: the render and the loss buffers. Per Gaussian: projected splat, gradients,
            // statistics (130 bytes) and about 10 entries of 20 bytes in the sorted tile lists.
            const double working = pixels * 180.0 + gaussians * 330.0;
            const double fast = photoBytes + working + gaussians * parameterBytes * 7.0;
            const double small = pixels * 4.0 + working + gaussians * parameterBytes * 6.0;

            GLint64 largestBlock = 0;
            glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &largestBlock);

            const double free = static_cast<double>(Gpu::freeMemory());      // 0 = unknown
            saveMemory = (free > 0.0 && fast > 0.9 * free) || photoBytes > static_cast<size_t>(largestBlock);

            std::cout << "Video memory: up to " << std::fixed << std::setprecision(1) << (saveMemory ? small : fast) / GB
                << " GB needed for " << config.maxGaussians << " Gaussians, " << free / GB << " GB free"
                << (saveMemory ? " -> memory-saving layout (same quality)" : "") << std::defaultfloat << std::endl;

            if (saveMemory && free > 0.0 && small > free) {
                std::cout << "WARNING: this may not fit in video memory. Windows then uses normal RAM, which is much "
                    "slower. Fewer Gaussians fit better, e.g. GS_MAX_GAUSSIANS="
                    << static_cast<int>(std::max(0.1, std::floor(10.0 * std::max(0.0, free - pixels * 184.0)
                        / (330.0 + parameterBytes * 6.0) / 1e6) / 10.0) * 1e6) << std::endl;
            }

            // Hard limit of the driver: one buffer holds all Gaussians.
            const double mostGaussians = static_cast<double>(largestBlock) / parameterBytes;
            if (gaussians > mostGaussians) {
                config.maxGaussians = static_cast<uint32_t>(0.9 * mostGaussians);
                std::cout << "WARNING: this graphics card allows at most " << config.maxGaussians << " Gaussians" << std::endl;
            }
        }

        // First pixel of the view's photo in the target buffer, sending it first when it is kept in RAM.
        uint32_t photoOffset(const TrainingView& view)
        {
            if (!saveMemory) return view.targetOffset;
            const size_t bytes = static_cast<size_t>(view.camera.width) * view.camera.height * 4;
            targets.ensure(bytes);
            uploadBuffer(targets.id, &hostTargets[view.targetOffset], bytes);
            return 0;
        }

        void resizePerGaussian()
        {
            grads.ensure(static_cast<size_t>(count) * kGaussianStride * 4);
            stats.ensure(static_cast<size_t>(count) * 16);
            clearBuffer(stats.id, 0, static_cast<size_t>(count) * 16);
        }

        float positionLr(int iteration) const
        {
            double t = std::clamp(static_cast<double>(iteration) / config.iterations, 0.0, 1.0);
            double lr = std::exp(std::log(config.positionLrInit) * (1.0 - t) + std::log(config.positionLrFinal) * t);
            return static_cast<float>(lr * extent);
        }

        void adamStep(int iteration)
        {
            const GLuint program = adamProgram;
            const float beta1 = 0.9f, beta2 = 0.999f;
            float lrs[6] = { positionLr(iteration), config.scaleLr, config.rotationLr, config.opacityLr,
                             config.featureLr, config.featureLr / 20.0f };

            glUseProgram(program);
            setUint(program, "uTotal", count * kGaussianStride);
            glUniform1fv(location(program, "uLr"), 6, lrs);
            setFloat(program, "uBeta1", beta1);
            setFloat(program, "uBeta2", beta2);
            setFloat(program, "uEps", 1e-15f);
            setFloat(program, "uBiasCorrection1", static_cast<float>(1.0 - std::pow(beta1, iteration)));
            setFloat(program, "uBiasCorrection2Sqrt", static_cast<float>(std::sqrt(1.0 - std::pow(beta2, iteration))));
            bindBuffer(0, params.id);
            bindBuffer(1, grads.id);
            bindBuffer(2, moments.id);
            bindBuffer(3, variances.id);
            dispatch1D(static_cast<uint64_t>(count) * kGaussianStride);
            storageBarrier();
        }

        void densify(int iteration)
        {
            const GLuint countProgram = densifyCountProgram, scatterProgram = densifyScatterProgram;

            densifyCounts.ensure((static_cast<size_t>(count) + 1) * 4);
            actions.ensure(static_cast<size_t>(count) * 4);
            clearBuffer(densifyCounts.id, static_cast<size_t>(count) * 4, 4);

            glUseProgram(countProgram);
            setUint(countProgram, "uCount", count);
            setInt(countProgram, "uDensify", 1);
            setFloat(countProgram, "uGradThreshold", config.densifyGradThreshold);
            setFloat(countProgram, "uPercentDense", config.percentDense);
            setFloat(countProgram, "uExtent", extent);
            setFloat(countProgram, "uMinOpacity", config.minOpacity);
            setInt(countProgram, "uSizeCheck", iteration > config.opacityResetInterval ? 1 : 0);
            setInt(countProgram, "uAllowGrowth", count < config.maxGaussians ? 1 : 0);
            bindBuffer(0, params.id);
            bindBuffer(1, stats.id);
            bindBuffer(2, densifyCounts.id);
            bindBuffer(3, actions.id);
            dispatch1D(count);
            storageBarrier();

            rasterizer.exclusiveScan(densifyCounts.id, count + 1);
            uint32_t newCount = downloadBuffer<uint32_t>(densifyCounts.id, 1, count)[0];

            size_t bytes = static_cast<size_t>(newCount) * kGaussianStride * 4;
            if (saveMemory) grads.release();      // rewritten by the next backward pass
            for (GpuBuffer* b : { &paramsNext, &momentsNext, &variancesNext }) b->ensure(bytes);

            glUseProgram(scatterProgram);
            setUint(scatterProgram, "uCount", count);
            setUint(scatterProgram, "uSeed", static_cast<uint32_t>(iteration));
            bindBuffer(0, params.id);
            bindBuffer(1, moments.id);
            bindBuffer(2, variances.id);
            bindBuffer(3, densifyCounts.id);
            bindBuffer(4, actions.id);
            bindBuffer(5, paramsNext.id);
            bindBuffer(6, momentsNext.id);
            bindBuffer(7, variancesNext.id);
            dispatch1D(count);
            storageBarrier();

            std::swap(params, paramsNext);
            std::swap(moments, momentsNext);
            std::swap(variances, variancesNext);
            count = newCount;
            if (saveMemory) {
                for (GpuBuffer* b : { &paramsNext, &momentsNext, &variancesNext }) b->release();
            }
            resizePerGaussian();
        }

        void resetOpacity()
        {
            const GLuint program = resetOpacityProgram;
            glUseProgram(program);
            setUint(program, "uCount", count);
            setFloat(program, "uMaxLogit", static_cast<float>(inverseSigmoid(0.01)));
            bindBuffer(0, params.id);
            bindBuffer(1, moments.id);
            bindBuffer(2, variances.id);
            dispatch1D(count);
            storageBarrier();
        }

        void preview(int iteration, const TrainingView& view, uint32_t targetOffset, double l1, double ssim)
        {
            int fw = 0, fh = 0;
            glfwGetFramebufferSize(window, &fw, &fh);
            glClearColor(0.06f, 0.06f, 0.07f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            rasterizer.present(fw, fh, targets.id, targetOffset);
            glfwSwapBuffers(window);

            std::ostringstream title;
            title << "Gaussian splatting  " << iteration << " / " << config.iterations << "  |  " << count
                << " Gaussians  |  L1 " << std::fixed << std::setprecision(4) << l1 << "  SSIM " << ssim
                << "  |  " << view.name << "  (left: render, right: photo)";
            glfwSetWindowTitle(window, title.str().c_str());
        }

        void train()
        {
            fs::create_directories(outputFolder);
            log.open(outputFolder / "training_log.csv");
            log << "iteration,gaussians,l1,ssim,list_size,ms_per_iteration\n";

            std::mt19937 rng(12345);
            std::vector<int> order;
            size_t cursor = 0;

            double l1 = 0.0, ssim = 0.0;
            auto windowStart = std::chrono::steady_clock::now();
            auto trainStart = windowStart;

            for (int iteration = 1; iteration <= config.iterations; ++iteration) {
                glfwPollEvents();
                if (glfwWindowShouldClose(window)) {
                    std::cout << "Window closed: stopping at iteration " << iteration << std::endl;
                    config.iterations = iteration - 1;
                    break;
                }

                if (cursor >= order.size()) {
                    order.resize(trainViews.size());
                    std::iota(order.begin(), order.end(), 0);
                    std::shuffle(order.begin(), order.end(), rng);
                    cursor = 0;
                }
                const TrainingView& view = trainViews[order[cursor++]];
                const size_t pixels = static_cast<size_t>(view.camera.width) * view.camera.height;
                const uint32_t targetOffset = photoOffset(view);
                rasterizer.mark("other (events, preview, logging)");
                int shDegree = std::min(config.maxShDegree, (iteration - 1) / config.shDegreeInterval);

                rasterizer.forward(params.id, count, view.camera, shDegree, background);
                loss.compute(rasterizer.imageBuffer(), targets.id, targetOffset,
                    view.camera.width, view.camera.height, config.lambdaDssim);
                rasterizer.mark("loss");
                bool densifying = iteration < config.densifyUntil;
                rasterizer.backward(params.id, count, view.camera, shDegree, background, loss.gradient(), grads.id,
                    densifying ? stats.id : 0);
                adamStep(iteration);
                rasterizer.mark("adam");

                if (densifying) {
                    if (iteration > config.densifyFrom && iteration % config.densifyInterval == 0) densify(iteration);
                    if (iteration % config.opacityResetInterval == 0) resetOpacity();
                }
                rasterizer.mark("densify");

                if (iteration % config.logInterval == 0 || iteration == 1) {
                    loss.readMeans(pixels, l1, ssim);
                    glFinish();
                    auto now = std::chrono::steady_clock::now();
                    double ms = std::chrono::duration<double, std::milli>(now - windowStart).count()
                        / (iteration == 1 ? 1 : config.logInterval);
                    windowStart = now;
                    double elapsed = std::chrono::duration<double>(now - trainStart).count();

                    std::cout << "[GS] it " << std::setw(5) << iteration << "  gaussians " << std::setw(8) << count
                        << "  L1 " << std::fixed << std::setprecision(4) << l1 << "  SSIM " << ssim
                        << "  list " << rasterizer.listSize() << "  " << std::setprecision(1) << ms << " ms/it"
                        << "  elapsed " << std::setprecision(0) << elapsed << " s" << std::defaultfloat << std::endl;
                    log << iteration << "," << count << "," << l1 << "," << ssim << "," << rasterizer.listSize() << "," << ms << "\n";
                    log.flush();

                    if (rasterizer.profiling) {
                        int n = iteration == 1 ? 1 : config.logInterval;
                        std::cout << "      ";
                        for (const auto& [stage, total] : rasterizer.stageMs) {
                            std::cout << stage << " " << std::fixed << std::setprecision(1) << total / n << "  ";
                        }
                        std::cout << std::defaultfloat << std::endl;
                        rasterizer.stageMs.clear();
                    }
                }

                if (iteration % config.previewInterval == 0) preview(iteration, view, targetOffset, l1, ssim);

                if (std::find(config.saveIterations.begin(), config.saveIterations.end(), iteration) != config.saveIterations.end()) {
                    evaluate(iteration);
                    save(iteration);
                }
            }
        }

        void evaluate(int iteration)
        {
            if (testViews.empty() && trainViews.empty()) return;
            int shDegree = std::min(config.maxShDegree, std::max(0, iteration - 1) / config.shDegreeInterval);
            fs::path folder = outputFolder / ("test_" + std::to_string(iteration));
            fs::create_directories(folder);

            std::ofstream report(folder / "metrics.txt");
            double sumPsnr = 0.0, sumSsim = 0.0, sumL1 = 0.0;
            for (const TrainingView& view : testViews) {
                const int width = view.camera.width, height = view.camera.height;
                const size_t values = static_cast<size_t>(width) * height * 3;
                rasterizer.forward(params.id, count, view.camera, shDegree, background);
                std::vector<float> render = downloadBuffer<float>(rasterizer.imageBuffer(), values);
                double l1 = 0.0, ssim = 0.0;
                std::vector<float> clamped(render);
                for (float& v : clamped) v = std::clamp(v, 0.0f, 1.0f);
                cpuLoss(clamped.data(), view.photo.data(), width, height, l1, ssim);
                double p = psnr(render.data(), view.photo.data(), values);
                sumPsnr += p;
                sumSsim += ssim;
                sumL1 += l1;
                report << view.name << "  PSNR " << p << "  SSIM " << ssim << "  L1 " << l1 << "\n";
                std::cout << "  test " << view.name << "  PSNR " << std::fixed << std::setprecision(2) << p
                    << " dB  SSIM " << std::setprecision(4) << ssim << std::defaultfloat << std::endl;
                savePng((folder / (view.name + ".png")).string(), { render, view.photo }, width, height);
            }

            if (!testViews.empty()) {
                double n = static_cast<double>(testViews.size());
                std::cout << "[GS] test views at iteration " << iteration << ": PSNR " << std::fixed << std::setprecision(2)
                    << sumPsnr / n << " dB, SSIM " << std::setprecision(4) << sumSsim / n << ", L1 " << sumL1 / n
                    << std::defaultfloat << " (" << testViews.size() << " held-out photos)" << std::endl;
                report << "MEAN  PSNR " << sumPsnr / n << "  SSIM " << sumSsim / n << "  L1 " << sumL1 / n << "\n";
            }
            report << "gaussians " << count << "\n";
        }

        void save(int iteration)
        {
            std::vector<float> all = downloadBuffer<float>(params.id, static_cast<size_t>(count) * kGaussianStride);

            // Keep only Gaussians some training camera can see and that are not
            // practically transparent: the rest were never fitted to any photo.
            std::vector<float> host;
            size_t kept = 0, unseen = 0, transparent = 0;
            host.reserve(all.size());
            for (size_t i = 0; i < count; ++i) {
                const float* g = &all[i * kGaussianStride];
                if (1.0 / (1.0 + std::exp(-g[10])) < config.minOpacity) { ++transparent; continue; }
                bool seen = false;
                for (const TrainingView& v : trainViews) {
                    const GaussianCamera& c = v.camera;
                    float z = c.R[6] * g[0] + c.R[7] * g[1] + c.R[8] * g[2] + c.t[2];
                    if (z <= rasterizer.nearPlane) continue;
                    float x = (c.R[0] * g[0] + c.R[1] * g[1] + c.R[2] * g[2] + c.t[0]) / z * c.fx + c.cx;
                    float y = (c.R[3] * g[0] + c.R[4] * g[1] + c.R[5] * g[2] + c.t[1]) / z * c.fy + c.cy;
                    float mx = 0.1f * c.width, my = 0.1f * c.height;
                    if (x >= -mx && x <= c.width + mx && y >= -my && y <= c.height + my) { seen = true; break; }
                }
                if (!seen) { ++unseen; continue; }
                host.insert(host.end(), g, g + kGaussianStride);
                ++kept;
            }

            std::string suffix = iteration == config.iterations ? std::string() : "_" + std::to_string(iteration);
            fs::path path = outputFolder / ("point_cloud" + suffix + ".ply");
            if (saveGaussianPly(path.string(), host, kept)) {
                std::cout << "Saved " << kept << " Gaussians to " << path.string() << " (dropped " << unseen
                    << " no training camera sees and " << transparent << " transparent)" << std::endl;
            }
            else {
                std::cout << "ERROR: could not write " << path.string() << std::endl;
            }

            // The subject alone, without the background around the cameras.
            std::vector<float> object;
            size_t objectCount = 0;
            if (objectRegion.valid && cropGaussiansToRegion(host, kept, objectRegion, object, objectCount)) {
                fs::path objectPath = outputFolder / ("point_cloud_object" + suffix + ".ply");
                if (saveGaussianPly(objectPath.string(), object, objectCount)) {
                    std::cout << "Saved " << objectCount << " object Gaussians (within " << objectRegion.radius
                        << " of the object centre) to " << objectPath.string() << std::endl;
                }
            }
        }
    };
}

namespace
{
    // Optional integer override from the environment (used for short test runs).
    int environmentInt(const char* name, int fallback)
    {
        char* value = nullptr;
        size_t length = 0;
        if (_dupenv_s(&value, &length, name) != 0 || value == nullptr) return fallback;
        int result = std::atoi(value);
        free(value);
        return result > 0 ? result : fallback;
    }

    // A whole number >= 0 from the environment, or the fallback.
    int environmentCount(const char* name, int fallback)
    {
        char* value = nullptr;
        size_t length = 0;
        if (_dupenv_s(&value, &length, name) != 0 || value == nullptr) return fallback;
        int result = std::atoi(value);
        bool digit = value[0] >= '0' && value[0] <= '9';
        free(value);
        return digit && result >= 0 ? result : fallback;
    }

    // A positive number from the environment, or the fallback.
    float environmentFloat(const char* name, float fallback)
    {
        char* value = nullptr;
        size_t length = 0;
        if (_dupenv_s(&value, &length, name) != 0 || value == nullptr) return fallback;
        float result = static_cast<float>(std::atof(value));
        free(value);
        return result > 0.0f ? result : fallback;
    }
}

bool runGaussianSplattingMode(GLFWwindow* window)
{
    TrainingConfig config;
    config.iterations = environmentInt("GS_ITERATIONS", config.iterations);
    config.maxLongSide = environmentInt("GS_MAX_SIDE", config.maxLongSide);
    config.backgroundPoints = environmentCount("GS_BACKGROUND", config.backgroundPoints);   // GS_BACKGROUND=0 disables
    // Quality settings that can be tuned without rebuilding.
    config.lambdaDssim = environmentFloat("GS_LAMBDA_DSSIM", config.lambdaDssim);
    config.densifyGradThreshold = environmentFloat("GS_DENSIFY_GRAD", config.densifyGradThreshold);
    config.densifyUntil = environmentInt("GS_DENSIFY_UNTIL", config.densifyUntil);
    config.minOpacity = environmentFloat("GS_MIN_OPACITY", config.minOpacity);
    config.opacityResetInterval = environmentInt("GS_OPACITY_RESET", config.opacityResetInterval);
    config.maxShDegree = std::clamp(environmentCount("GS_SH_DEGREE", config.maxShDegree), 0, 3);
    config.maxGaussians = static_cast<uint32_t>(environmentInt("GS_MAX_GAUSSIANS", static_cast<int>(config.maxGaussians)));
    config.positionLrInit = environmentFloat("GS_POSITION_LR", config.positionLrInit);
    config.positionLrFinal = config.positionLrInit / 100.0f;

    std::cout << "Settings: " << config.iterations << " iterations, photos up to " << config.maxLongSide
        << " px, lambda DSSIM " << config.lambdaDssim << ", densify gradient " << config.densifyGradThreshold
        << " until " << config.densifyUntil << ", min opacity " << config.minOpacity << ", opacity reset every "
        << config.opacityResetInterval << ", SH degree " << config.maxShDegree << ", max " << config.maxGaussians
        << " Gaussians, position lr " << config.positionLrInit << ", " << config.backgroundPoints << " background" << std::endl;

    glfwSetWindowSize(window, 1500, 520);
    Trainer trainer(window, config);
    trainer.setProfiling(environmentInt("GS_PROFILE", 0) != 0);
    return trainer.run();
}

// ---------------------------------------------------------------------------
// Gradient check
// ---------------------------------------------------------------------------

bool runGaussianGradientCheck()
{
    GaussianRasterizer rasterizer;
    GpuLoss loss;
    if (!rasterizer.initialize() || !loss.initialize()) return false;

    const int width = 48, height = 40;
    const uint32_t count = 14;
    const int shDegree = 3;
    const float lambda = 0.2f;
    float background[3] = { 0.1f, 0.2f, 0.3f };

    GaussianCamera camera;
    camera.fx = 52.0f;
    camera.fy = 50.0f;
    camera.cx = 23.5f;
    camera.cy = 19.5f;
    camera.width = width;
    camera.height = height;
    // A slightly rotated, translated camera.
    float angle = 0.1f;
    float R[9] = { std::cos(angle), 0, std::sin(angle), 0, 1, 0, -std::sin(angle), 0, std::cos(angle) };
    std::copy(R, R + 9, camera.R);
    camera.t[0] = 0.1f; camera.t[1] = -0.05f; camera.t[2] = 0.2f;
    rasterizer.nearPlane = 0.05f;
    rasterizer.farPlane = 100.0f;
    rasterizer.minAlpha = 0.0f;      // no alpha cut-off and no 3-sigma clipping,
    rasterizer.radiusSigma = 60.0f;  // so the loss is smooth for finite differences

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> host(count * kGaussianStride, 0.0f);
    for (uint32_t i = 0; i < count; ++i) {
        float* p = &host[i * kGaussianStride];
        float z = 2.5f + 1.0f * u(rng);
        p[0] = 0.8f * u(rng) * z / 2.0f;
        p[1] = 0.7f * u(rng) * z / 2.0f;
        p[2] = z;
        for (int k = 0; k < 3; ++k) p[3 + k] = std::log(0.12f + 0.08f * u(rng));
        for (int k = 0; k < 4; ++k) p[6 + k] = u(rng) + (k == 0 ? 1.5f : 0.0f);
        p[10] = 0.5f * u(rng);
        for (int k = 0; k < 48; ++k) p[11 + k] = (k < 3 ? 0.8f : 0.25f) * u(rng);
    }

    std::vector<float> targetRgb(width * height * 3);
    for (float& v : targetRgb) v = 0.5f + 0.45f * u(rng);
    std::vector<uint32_t> packed = packRgba(targetRgb);
    for (size_t p = 0; p < packed.size(); ++p) {   // use the quantised values on the CPU too
        for (int c = 0; c < 3; ++c) targetRgb[3 * p + c] = ((packed[p] >> (8 * c)) & 255u) / 255.0f;
    }

    GpuBuffer paramBuffer, gradBuffer, targetBuffer;
    paramBuffer.ensure(host.size() * 4);
    gradBuffer.ensure(host.size() * 4);
    targetBuffer.ensure(packed.size() * 4);
    uploadBuffer(targetBuffer.id, packed.data(), packed.size() * 4);

    auto evaluateLoss = [&](const std::vector<float>& values) {
        uploadBuffer(paramBuffer.id, values.data(), values.size() * 4);
        rasterizer.forward(paramBuffer.id, count, camera, shDegree, background);
        std::vector<float> image = downloadBuffer<float>(rasterizer.imageBuffer(), width * height * 3);
        double l1 = 0.0, ssim = 0.0;
        cpuLoss(image.data(), targetRgb.data(), width, height, l1, ssim);
        return (1.0 - lambda) * l1 + lambda * (1.0 - ssim);
    };

    // Analytic gradient.
    uploadBuffer(paramBuffer.id, host.data(), host.size() * 4);
    rasterizer.forward(paramBuffer.id, count, camera, shDegree, background);
    loss.compute(rasterizer.imageBuffer(), targetBuffer.id, 0, width, height, lambda);
    rasterizer.backward(paramBuffer.id, count, camera, shDegree, background, loss.gradient(), gradBuffer.id, 0);
    std::vector<float> analytic = downloadBuffer<float>(gradBuffer.id, host.size());

    double base = evaluateLoss(host);
    std::cout << "[GS check] loss " << base << " (" << count << " Gaussians, " << width << "x" << height
        << ", list " << rasterizer.listSize() << ")" << std::endl;

    const char* groupNames[] = { "position", "log scale", "rotation", "opacity", "SH DC", "SH rest" };
    std::vector<std::vector<double>> errors(6);
    double worst = 0.0;
    for (uint32_t i = 0; i < count; ++i) {
        for (int k = 0; k < kGaussianStride; ++k) {
            size_t index = static_cast<size_t>(i) * kGaussianStride + k;
            int group = k < 3 ? 0 : k < 6 ? 1 : k < 10 ? 2 : k < 11 ? 3 : k < 14 ? 4 : 5;
            float eps = group == 0 ? 2e-3f : 2e-3f;

            std::vector<float> plus = host, minus = host;
            plus[index] += eps;
            minus[index] -= eps;
            double numeric = (evaluateLoss(plus) - evaluateLoss(minus)) / (2.0 * eps);
            double a = analytic[index];
            double scale = std::max({ std::abs(a), std::abs(numeric), 1e-5 });
            double error = std::abs(a - numeric) / scale;
            errors[group].push_back(error);
            if (error > 0.05 && std::max(std::abs(a), std::abs(numeric)) > 1e-5) {
                std::cout << "  mismatch g" << i << " p" << k << " (" << groupNames[group] << "): analytic " << a
                    << " numeric " << numeric << std::endl;
            }
            worst = std::max(worst, error);
        }
    }

    bool pass = true;
    for (int g = 0; g < 6; ++g) {
        std::vector<double>& e = errors[g];
        std::sort(e.begin(), e.end());
        double median = e[e.size() / 2];
        double p90 = e[e.size() * 9 / 10];
        std::cout << "[GS check] " << std::setw(10) << groupNames[g] << ": median rel. error " << median
            << ", 90th percentile " << p90 << std::endl;
        if (median > 0.02) pass = false;
    }
    std::cout << "[GS check] " << (pass ? "PASS" : "FAIL") << std::endl;

    return pass;
}


// ---------------------------------------------------------------------------
// Object region: where the photographed subject is.
//
// Every camera of an object capture points at the subject, so the subject's
// centre is the point closest (least squares) to all the cameras' optical
// axes. Its radius comes from the sparse points near that centre.
// ---------------------------------------------------------------------------

bool estimateObjectRegion(const SparseModel& model, ObjectRegion& region, bool verbose)
{
    region = ObjectRegion{};

    double A[3][3] = {}, b[3] = {};
    std::vector<std::array<double, 3>> centres;
    for (const SparseCamera& cam : model.cameras) {
        if (!cam.registered) continue;
        const float* R = cam.R;
        double C[3], d[3];
        for (int k = 0; k < 3; ++k) {
            C[k] = -(R[0 * 3 + k] * cam.t[0] + R[1 * 3 + k] * cam.t[1] + R[2 * 3 + k] * cam.t[2]);
            d[k] = R[2 * 3 + k];   // optical axis in world = third row of R
        }
        centres.push_back({ C[0], C[1], C[2] });
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                double m = (r == c ? 1.0 : 0.0) - d[r] * d[c];
                A[r][c] += m;
                b[r] += m * C[c];
            }
        }
    }
    if (centres.size() < 2) return false;

    // Solve A p = b (3x3, Cramer's rule; A is well conditioned unless all axes are parallel).
    auto det3 = [](double m[3][3]) {
        return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
             - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
             + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    };
    double D = det3(A);
    if (std::fabs(D) < 1e-9) return false;
    double p[3];
    for (int k = 0; k < 3; ++k) {
        double M[3][3];
        std::memcpy(M, A, sizeof(M));
        for (int r = 0; r < 3; ++r) M[r][k] = b[r];
        p[k] = det3(M) / D;
    }

    std::vector<double> camDist;
    for (const auto& C : centres) {
        camDist.push_back(std::sqrt((C[0] - p[0]) * (C[0] - p[0]) + (C[1] - p[1]) * (C[1] - p[1]) + (C[2] - p[2]) * (C[2] - p[2])));
    }
    std::sort(camDist.begin(), camDist.end());
    double cameraDistance = camDist[camDist.size() / 2];

    // Sparse points closer than 0.6x the camera distance belong to the subject
    // (and what it stands on); the rest are background.
    std::vector<double> near;
    for (const SparsePoint& pt : model.points) {
        double dx = pt.x - p[0], dy = pt.y - p[1], dz = pt.z - p[2];
        double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (r < 0.6 * cameraDistance) near.push_back(r);
    }
    std::sort(near.begin(), near.end());

    double radius = 0.25 * cameraDistance;   // fallback: a quarter of the way to the cameras
    if (near.size() >= 20) {
        radius = environmentFloat("GS_CROP_SCALE", 1.25f) * near[static_cast<size_t>(0.95 * (near.size() - 1))];
    }
    radius = std::clamp(radius, 0.05 * cameraDistance, 0.6 * cameraDistance);

    for (int k = 0; k < 3; ++k) region.centre[k] = static_cast<float>(p[k]);
    region.radius = static_cast<float>(radius);
    region.cameraDistance = static_cast<float>(cameraDistance);
    region.valid = true;

    if (verbose) {
        auto pct = [](const std::vector<double>& v, double q) { return v.empty() ? 0.0 : v[static_cast<size_t>(q * (v.size() - 1))]; };
        std::cout << std::fixed << std::setprecision(3)
            << "Object region: centre (" << p[0] << ", " << p[1] << ", " << p[2] << "), radius " << radius
            << ", camera distance " << cameraDistance << " (min " << camDist.front() << ", max " << camDist.back() << ")\n"
            << "  sparse points within 0.6x camera distance: " << near.size() << " / " << model.points.size()
            << "; their distance 50% " << pct(near, 0.5) << ", 90% " << pct(near, 0.9) << ", 95% " << pct(near, 0.95)
            << std::defaultfloat << std::endl;
    }
    return true;
}

bool cropGaussiansToRegion(const std::vector<float>& params, size_t count, const ObjectRegion& region,
    std::vector<float>& kept, size_t& keptCount)
{
    kept.clear();
    keptCount = 0;
    const float r2 = region.radius * region.radius;
    // Tunable without rebuilding: GS_CROP_MAX_SIZE (fraction of the radius) and GS_CROP_MIN_OPACITY.
    const float maxSize = environmentFloat("GS_CROP_MAX_SIZE", 0.5f) * region.radius;
    const float minOpacity = environmentFloat("GS_CROP_MIN_OPACITY", 0.02f);
    for (size_t i = 0; i < count; ++i) {
        const float* g = &params[i * kGaussianStride];
        float dx = g[0] - region.centre[0], dy = g[1] - region.centre[1], dz = g[2] - region.centre[2];
        if (dx * dx + dy * dy + dz * dz > r2) continue;
        // A Gaussian larger than the whole region is background smeared across it.
        float largest = std::exp(std::max({ g[3], g[4], g[5] }));
        if (largest > maxSize) continue;
        // Nearly transparent ones inside the region are haze, not surface.
        if (1.0f / (1.0f + std::exp(-g[10])) < minOpacity) continue;
        kept.insert(kept.end(), g, g + kGaussianStride);
        ++keptCount;
    }
    return keptCount > 0;
}

bool runGaussianAnalysis()
{
    std::cout << "\n=============== Gaussian Splatting Analysis ===============" << std::endl;
    SparseModel model;
    std::string sparsePath = (fs::path(Settings::sparseFolder) / "sparse.bin").string();
    if (!loadSparseModel(sparsePath, model)) {
        std::cout << "ERROR: cannot read " << sparsePath << std::endl;
        return false;
    }
    ObjectRegion region;
    if (!estimateObjectRegion(model, region, true)) {
        std::cout << "ERROR: could not find the object region" << std::endl;
        return false;
    }

    std::string plyPath = (fs::path(Settings::gaussianFolder) / "point_cloud.ply").string();
    std::vector<float> params;
    size_t count = 0;
    if (!loadGaussianPly(plyPath, params, count)) {
        std::cout << "ERROR: cannot read " << plyPath << std::endl;
        return false;
    }

    // Bins in units of the camera distance.
    const double edges[] = { 0.0, 0.1, 0.25, 0.5, 0.8, 1.2, 2.0, 5.0, 1e30 };
    const int bins = 8;
    size_t n[bins] = {}, opaque[bins] = {}, big[bins] = {};
    double opacitySum[bins] = {}, saturationSum[bins] = {};
    size_t inRegion = 0;
    for (size_t i = 0; i < count; ++i) {
        const float* g = &params[i * kGaussianStride];
        double dx = g[0] - region.centre[0], dy = g[1] - region.centre[1], dz = g[2] - region.centre[2];
        double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (r <= region.radius) ++inRegion;
        double u = r / region.cameraDistance;
        int bin = 0;
        while (bin < bins - 1 && u >= edges[bin + 1]) ++bin;
        double opacity = 1.0 / (1.0 + std::exp(-g[10]));
        double rgb[3];
        for (int c = 0; c < 3; ++c) rgb[c] = std::clamp(0.5 + 0.28209479177387814 * g[11 + c], 0.0, 1.0);
        double mx = std::max({ rgb[0], rgb[1], rgb[2] }), mn = std::min({ rgb[0], rgb[1], rgb[2] });
        ++n[bin];
        opacitySum[bin] += opacity;
        if (opacity > 0.5) ++opaque[bin];
        saturationSum[bin] += mx > 1e-6 ? (mx - mn) / mx : 0.0;
        if (std::exp(std::max({ g[3], g[4], g[5] })) > 0.05 * region.cameraDistance) ++big[bin];
    }

    std::cout << count << " Gaussians in " << plyPath << "; " << inRegion << " inside the object region" << std::endl;
    std::cout << "distance / camera distance | count | mean opacity | opacity > 0.5 | mean saturation | large" << std::endl;
    for (int bin = 0; bin < bins; ++bin) {
        if (n[bin] == 0) continue;
        std::cout << std::fixed << std::setprecision(2) << "  " << edges[bin] << " - " << (bin == bins - 1 ? 99.0 : edges[bin + 1])
            << " | " << n[bin] << " | " << opacitySum[bin] / n[bin] << " | " << opaque[bin]
            << " | " << saturationSum[bin] / n[bin] << " | " << big[bin] << std::defaultfloat << std::endl;
    }

    // Object-only copy of this model, for the viewer and other splat viewers.
    std::vector<float> object;
    size_t objectCount = 0;
    if (cropGaussiansToRegion(params, count, region, object, objectCount)) {
        std::string objectPath = (fs::path(Settings::gaussianFolder) / "point_cloud_object.ply").string();
        if (saveGaussianPly(objectPath, object, objectCount)) {
            std::cout << "Saved " << objectCount << " object Gaussians to " << objectPath << std::endl;
        }
    }
    return true;
}
