#define NOMINMAX
#include "Viewer.h"
#include "Gpu.h"

#include "Settings.h"
#include "Triangulation.h"
#include "BundleAdjustment.h"
#include "GaussianSplatting.h"

#include <imgui/imgui.h>
#include <imgui/imgui_impl_glfw.h>
#include <imgui/imgui_impl_opengl3.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace
{
    const char* vertexSource = R"(
        #version 430 core
        layout(location = 0) in vec3 position;
        layout(location = 1) in vec3 color;
        uniform mat4 viewProjection;
        uniform float pointSize;
        out vec3 vertexColor;
        void main()
        {
            gl_Position = viewProjection * vec4(position, 1.0);
            gl_PointSize = pointSize;
            vertexColor = color;
        }
    )";

    const char* fragmentSource = R"(
        #version 430 core
        in vec3 vertexColor;
        uniform bool roundPoints;
        out vec4 fragColor;
        void main()
        {
            if (roundPoints && length(gl_PointCoord - vec2(0.5)) > 0.5)
                discard;
            fragColor = vec4(vertexColor, 1.0);
        }
    )";

    GLuint compileStage(GLenum type, const char* source)
    {
        GLuint shader = glCreateShader(type);
        glShaderSource(shader, 1, &source, nullptr);
        glCompileShader(shader);

        GLint ok = 0;
        glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[1024];
            glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
            std::cout << "ERROR: viewer shader: " << log << std::endl;
        }
        return shader;
    }

    GLuint createProgram()
    {
        GLuint vs = compileStage(GL_VERTEX_SHADER, vertexSource);
        GLuint fs = compileStage(GL_FRAGMENT_SHADER, fragmentSource);

        GLuint program = glCreateProgram();
        glAttachShader(program, vs);
        glAttachShader(program, fs);
        glLinkProgram(program);
        glDeleteShader(vs);
        glDeleteShader(fs);

        GLint ok = 0;
        glGetProgramiv(program, GL_LINK_STATUS, &ok);
        if (!ok) {
            char log[1024];
            glGetProgramInfoLog(program, sizeof(log), nullptr, log);
            std::cout << "ERROR: viewer program: " << log << std::endl;
        }
        return program;
    }

    // Interleaved position + colour, uploaded as one buffer.
    struct Vertex
    {
        glm::vec3 position;
        glm::vec3 color;
    };

    struct Mesh
    {
        GLuint vao = 0;
        GLuint vbo = 0;
        GLsizei count = 0;

        void create()
        {
            glGenVertexArrays(1, &vao);
            glGenBuffers(1, &vbo);
            glBindVertexArray(vao);
            glBindBuffer(GL_ARRAY_BUFFER, vbo);
            glEnableVertexAttribArray(0);
            glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)0);
            glEnableVertexAttribArray(1);
            glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)sizeof(glm::vec3));
            glBindVertexArray(0);
        }

        void upload(const std::vector<Vertex>& vertices)
        {
            glBindBuffer(GL_ARRAY_BUFFER, vbo);
            glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(Vertex), vertices.data(), GL_STATIC_DRAW);
            count = static_cast<GLsizei>(vertices.size());
        }

        void draw(GLenum mode) const
        {
            if (count == 0) return;
            glBindVertexArray(vao);
            glDrawArrays(mode, 0, count);
        }

        void destroy()
        {
            glDeleteBuffers(1, &vbo);
            glDeleteVertexArrays(1, &vao);
        }
    };

    struct ModelSource
    {
        const char* label;
        const char* folder;
    };

    const ModelSource sources[] = {
        { "Sparse reconstruction (mode 8)", Settings::sparseFolder },
        { "Bundle adjustment (mode 7)",     Settings::bundleAdjustmentFolder },
        { "Triangulation (mode 6)",         Settings::triangulationFolder },
    };
    constexpr int sourceCount = static_cast<int>(sizeof(sources) / sizeof(sources[0]));

    std::string sourcePath(int index)
    {
        return (std::filesystem::path(sources[index].folder) / "sparse.bin").string();
    }

    glm::mat3 rotationOf(const SparseCamera& camera)
    {
        // SparseCamera::R is row-major; glm is column-major.
        return glm::transpose(glm::make_mat3(camera.R));
    }

    glm::vec3 errorColor(float error, float maxError)
    {
        // Blue (good) -> green -> yellow -> red (bad).
        float t = std::clamp(error / std::max(maxError, 1e-3f), 0.0f, 1.0f);
        if (t < 1.0f / 3.0f) return glm::mix(glm::vec3(0.15f, 0.35f, 1.0f), glm::vec3(0.1f, 0.9f, 0.3f), t * 3.0f);
        if (t < 2.0f / 3.0f) return glm::mix(glm::vec3(0.1f, 0.9f, 0.3f), glm::vec3(1.0f, 0.9f, 0.1f), t * 3.0f - 1.0f);
        return glm::mix(glm::vec3(1.0f, 0.9f, 0.1f), glm::vec3(1.0f, 0.15f, 0.1f), t * 3.0f - 2.0f);
    }

    class Viewer
    {
    public:
        explicit Viewer(GLFWwindow* window) : window(window) {}

        void run()
        {
            program = createProgram();
            points.create();
            lines.create();

            // Open the newest stage that has a saved model.
            for (int i = 0; i < sourceCount; ++i) {
                if (std::filesystem::exists(sourcePath(i))) {
                    load(i);
                    break;
                }
            }

            splatRendererReady = splatRenderer.initialize();
            loadSplats();
            showSplats = splatCount > 0;
            frame();

            while (!glfwWindowShouldClose(window)) {
                glfwPollEvents();

                ImGui_ImplOpenGL3_NewFrame();
                ImGui_ImplGlfw_NewFrame();
                ImGui::NewFrame();

                handleKeys();
                handleMouse();
                drawPanel();

                if (dirty) {
                    rebuild();
                    dirty = false;
                }

                render();

                ImGui::Render();
                ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
                glfwSwapBuffers(window);
            }

            points.destroy();
            lines.destroy();
            glDeleteProgram(program);
            splatRenderer.release();
            splatBuffer.release();
        }

    private:
        GLFWwindow* window;
        GLuint program = 0;
        Mesh points;
        Mesh lines;

        SparseModel model;
        int source = -1;
        std::string status = "No sparse.bin found. Run mode 6, 7 or 8 first.";
        bool dirty = false;

        // Display frame: model points are re-centred on the median point and
        // rotated so the cameras' average "up" is +Y.
        glm::vec3 centre = glm::vec3(0.0f);
        glm::mat3 align = glm::mat3(1.0f);
        float extent = 1.0f;
        float frustumDepth = 0.1f;

        // Statistics for the panel.
        int registeredCameras = 0;
        size_t observationCount = 0;
        float meanError = 0.0f;

        // Orbit camera.
        glm::vec3 target = glm::vec3(0.0f);
        float yaw = 0.0f;
        float pitch = 0.35f;
        float distance = 3.0f;
        int lookThrough = -1;   // camera index, or -1 for orbit

        // Trained Gaussians (mode 10), drawn by the splatting rasterizer.
        GaussianRasterizer splatRenderer;
        bool splatRendererReady = false;
        GpuBuffer splatBuffer;
        uint32_t splatCount = 0;
        bool showSplats = false;
        std::string splatStatus;
        bool splatsWithBackground = false;   // false: object-only model when there is one
        bool splatObjectAvailable = false;
        bool splatObjectFrame = false;        // the loaded splats are the object only
        glm::vec3 splatCentre = glm::vec3(0.0f);
        float splatRadius = 1.0f;

        void loadSplats()
        {
            // The object-only model (written next to point_cloud.ply by mode 10 and by
            // --mode gs-analyze) by default: the full model also holds the background
            // around the cameras, which from outside hides the subject.
            std::filesystem::path folder(Settings::gaussianFolder);
            std::string path = (folder / "point_cloud.ply").string();
            std::string objectPath = (folder / "point_cloud_object.ply").string();
            splatObjectAvailable = std::filesystem::exists(objectPath);
            if (!splatsWithBackground && splatObjectAvailable) path = objectPath;
            std::vector<float> params;
            size_t count = 0;
            splatCount = 0;
            if (!std::filesystem::exists(path)) {
                splatStatus = "No Gaussians yet (run mode 10).";
                return;
            }
            if (!splatRendererReady || !loadGaussianPly(path, params, count)) {
                splatStatus = "Could not read " + path;
                return;
            }
            splatBuffer.ensure(params.size() * sizeof(float));
            glBindBuffer(GL_SHADER_STORAGE_BUFFER, splatBuffer.id);
            glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, params.size() * sizeof(float), params.data());
            splatCount = static_cast<uint32_t>(count);
            splatStatus = std::to_string(count) + " Gaussians from " + path;

            // Where the loaded splats are: median position and 90th-percentile distance.
            splatObjectFrame = (path == objectPath);
            if (count > 0) {
                std::vector<float> axis(count);
                for (int k = 0; k < 3; ++k) {
                    for (size_t i = 0; i < count; ++i) axis[i] = params[i * kGaussianStride + k];
                    std::nth_element(axis.begin(), axis.begin() + count / 2, axis.end());
                    splatCentre[k] = axis[count / 2];
                }
                for (size_t i = 0; i < count; ++i) {
                    const float* p = &params[i * kGaussianStride];
                    axis[i] = glm::length(glm::vec3(p[0], p[1], p[2]) - splatCentre);
                }
                size_t q = static_cast<size_t>(0.9 * static_cast<double>(count - 1));
                std::nth_element(axis.begin(), axis.begin() + q, axis.end());
                splatRadius = std::max(axis[q], 1e-4f);
            }
        }

        // Renders the splats from the current view into the framebuffer.
        void renderSplats(const glm::mat4& view, const glm::mat4& projection, int width, int height)
        {
            glm::mat3 flip(1, 0, 0, 0, -1, 0, 0, 0, -1);
            glm::mat3 V = glm::mat3(view);
            glm::vec3 Vt = glm::vec3(view[3]);
            glm::mat3 R = flip * V * align;
            glm::vec3 t = flip * (Vt - V * align * centre);

            GaussianCamera camera;
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) camera.R[r * 3 + c] = R[c][r];
                camera.t[r] = t[r];
            }
            camera.width = width;
            camera.height = height;
            camera.fx = projection[0][0] * 0.5f * width;
            camera.fy = projection[1][1] * 0.5f * height;
            camera.cx = 0.5f * width - 0.5f;
            camera.cy = 0.5f * height - 0.5f;

            splatRenderer.nearPlane = 0.002f * extent;
            splatRenderer.farPlane = 1000.0f * extent;
            const float background[3] = { 0.08f, 0.08f, 0.1f };
            splatRenderer.forward(splatBuffer.id, splatCount, camera, 3, background);
            splatRenderer.present(width, height);
        }

        // Panel settings.
        float pointSize = 3.0f;
        bool colorByError = false;
        float maxError = 2.0f;
        bool showCameras = true;
        bool showPath = true;
        float frustumScale = 1.0f;
        int selected = -1;

        glm::vec3 toDisplay(const glm::vec3& world) const
        {
            return align * (world - centre);
        }

        void load(int index)
        {
            SparseModel loaded;
            if (!loadSparseModel(sourcePath(index), loaded)) {
                status = "Could not read " + sourcePath(index);
                return;
            }

            model = std::move(loaded);
            source = index;
            selected = -1;
            lookThrough = -1;
            computeFrame();
            frame();
            dirty = true;

            status = "Loaded " + sourcePath(index);
            std::cout << "Viewer: " << status << " (" << registeredCameras << " cameras, "
                << model.points.size() << " points)" << std::endl;
        }

        void computeFrame()
        {
            registeredCameras = 0;
            observationCount = 0;
            double errorSum = 0.0;

            glm::vec3 up(0.0f), forward(0.0f);
            for (const SparseCamera& camera : model.cameras) {
                if (!camera.registered) continue;
                ++registeredCameras;
                glm::mat3 R = rotationOf(camera);
                // Rows of R are the camera axes in world coordinates; image y points down.
                up -= glm::vec3(R[0][1], R[1][1], R[2][1]);
                forward += glm::vec3(R[0][2], R[1][2], R[2][2]);
            }

            // Robust centre and size: per-axis median, 90th-percentile radius.
            std::vector<float> xs, ys, zs;
            for (const SparsePoint& p : model.points) {
                xs.push_back(p.x); ys.push_back(p.y); zs.push_back(p.z);
                observationCount += p.observations.size();
                errorSum += p.meanError;
            }
            meanError = model.points.empty() ? 0.0f : static_cast<float>(errorSum / model.points.size());

            auto median = [](std::vector<float>& v) {
                if (v.empty()) return 0.0f;
                std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
                return v[v.size() / 2];
            };
            centre = glm::vec3(median(xs), median(ys), median(zs));

            if (glm::length(up) < 1e-6f) up = glm::vec3(0, -1, 0);
            if (glm::length(forward) < 1e-6f) forward = glm::vec3(0, 0, 1);
            glm::vec3 yAxis = glm::normalize(up);
            glm::vec3 zAxis = -(forward - glm::dot(forward, yAxis) * yAxis);
            zAxis = glm::length(zAxis) < 1e-6f ? glm::vec3(0, 0, 1) : glm::normalize(zAxis);
            glm::vec3 xAxis = glm::cross(yAxis, zAxis);
            // Rows are the display axes.
            align = glm::transpose(glm::mat3(xAxis, yAxis, zAxis));

            // Scene size: 90th-percentile point radius, or the furthest camera
            // if the cameras sit outside the points (they usually do).
            std::vector<float> radii;
            for (const SparsePoint& p : model.points) {
                radii.push_back(glm::length(glm::vec3(p.x, p.y, p.z) - centre));
            }
            float pointRadius = 0.0f;
            if (!radii.empty()) {
                size_t k = radii.size() * 9 / 10;
                std::nth_element(radii.begin(), radii.begin() + k, radii.end());
                pointRadius = radii[k];
            }

            std::vector<float> cameraRadii;
            for (const SparseCamera& camera : model.cameras) {
                if (camera.registered) cameraRadii.push_back(glm::length(cameraCentre(camera) - centre));
            }
            float cameraRadius = 0.0f;
            if (!cameraRadii.empty()) {
                std::nth_element(cameraRadii.begin(), cameraRadii.begin() + cameraRadii.size() / 2, cameraRadii.end());
                cameraRadius = cameraRadii[cameraRadii.size() / 2];
            }

            extent = std::max({ pointRadius, cameraRadius, 1e-4f });
            frustumDepth = 0.12f * (cameraRadius > 0.0f ? cameraRadius : extent);
        }

        static glm::vec3 cameraCentre(const SparseCamera& camera)
        {
            return -glm::transpose(rotationOf(camera)) * glm::make_vec3(camera.t);
        }

        void frame()
        {
            target = glm::vec3(0.0f);
            distance = 2.5f * extent;
            lookThrough = -1;

            // Object-only splats: frame the object, not the camera rings.
            if (showSplats && splatCount > 0 && splatObjectFrame) {
                target = align * (splatCentre - centre);
                distance = 3.5f * splatRadius;
            }

            // Start behind the average camera so the view resembles the photos.
            yaw = 0.0f;
            pitch = 0.6f;
        }

        void rebuild()
        {
            std::vector<Vertex> pointVertices;
            pointVertices.reserve(model.points.size());
            for (const SparsePoint& p : model.points) {
                glm::vec3 color = colorByError
                    ? errorColor(p.meanError, maxError)
                    : glm::vec3(p.r, p.g, p.b) / 255.0f;
                pointVertices.push_back({ toDisplay(glm::vec3(p.x, p.y, p.z)), color });
            }
            points.upload(pointVertices);

            std::vector<Vertex> lineVertices;
            const float depth = frustumDepth * frustumScale;
            glm::vec3 previous(0.0f);
            bool havePrevious = false;

            for (int i = 0; i < static_cast<int>(model.cameras.size()); ++i) {
                const SparseCamera& camera = model.cameras[i];
                if (!camera.registered) continue;

                glm::mat3 Rt = glm::transpose(rotationOf(camera));
                glm::vec3 t = glm::make_vec3(camera.t);
                glm::vec3 c = toDisplay(-Rt * t);
                glm::vec3 color = i == selected ? glm::vec3(1.0f) : glm::vec3(1.0f, 0.55f, 0.1f);

                // Image corners at the given depth, back into world coordinates.
                float w = 2.0f * camera.cx, h = 2.0f * camera.cy;
                auto corner = [&](float u, float v) {
                    glm::vec3 local((u - camera.cx) / camera.fx * depth, (v - camera.cy) / camera.fy * depth, depth);
                    return toDisplay(Rt * (local - t));
                };
                glm::vec3 k[4] = { corner(0, 0), corner(w, 0), corner(w, h), corner(0, h) };

                if (showCameras) {
                    for (int j = 0; j < 4; ++j) {
                        lineVertices.push_back({ c, color });
                        lineVertices.push_back({ k[j], color });
                        lineVertices.push_back({ k[j], color });
                        lineVertices.push_back({ k[(j + 1) % 4], color });
                    }
                    // Small triangle above the top edge marks "up" in the image.
                    glm::vec3 tip = corner(0.5f * w, -0.25f * h);
                    lineVertices.push_back({ k[0], color });
                    lineVertices.push_back({ tip, color });
                    lineVertices.push_back({ tip, color });
                    lineVertices.push_back({ k[1], color });
                }

                if (showPath && havePrevious) {
                    glm::vec3 pathColor(0.4f, 0.75f, 1.0f);
                    lineVertices.push_back({ previous, pathColor });
                    lineVertices.push_back({ c, pathColor });
                }
                previous = c;
                havePrevious = true;
            }
            lines.upload(lineVertices);
        }

        void viewMatrices(float aspect, glm::mat4& view, glm::mat4& projection) const
        {
            float nearPlane = 0.001f * extent;
            float farPlane = 100.0f * extent;

            if (lookThrough >= 0) {
                const SparseCamera& camera = model.cameras[lookThrough];
                glm::mat3 R = rotationOf(camera);

                // Display -> world -> camera, then flip y and z for OpenGL.
                glm::mat3 rotation = R * glm::transpose(align);
                glm::vec3 translation = R * centre + glm::make_vec3(camera.t);
                glm::mat3 flip(1, 0, 0, 0, -1, 0, 0, 0, -1);

                view = glm::mat4(flip * rotation);
                view[3] = glm::vec4(flip * translation, 1.0f);

                float fovY = 2.0f * std::atan(camera.cy / camera.fy);
                projection = glm::perspective(fovY, aspect, nearPlane, farPlane);
                return;
            }

            glm::vec3 offset(std::cos(pitch) * std::sin(yaw), std::sin(pitch), std::cos(pitch) * std::cos(yaw));
            view = glm::lookAt(target + distance * offset, target, glm::vec3(0, 1, 0));
            projection = glm::perspective(glm::radians(45.0f), aspect, nearPlane, farPlane);
        }

        // Step the "look through" camera to the next/previous registered one.
        void stepCamera(int direction)
        {
            const int n = static_cast<int>(model.cameras.size());
            if (n == 0) return;
            int i = lookThrough >= 0 ? lookThrough : (direction > 0 ? -1 : n);
            for (int step = 0; step < n; ++step) {
                i = (i + direction + n) % n;
                if (model.cameras[i].registered) {
                    lookThrough = i;
                    selected = i;
                    dirty = true;
                    return;
                }
            }
        }

        void handleKeys()
        {
            ImGuiIO& io = ImGui::GetIO();
            if (io.WantCaptureKeyboard) return;

            if (ImGui::IsKeyPressed(ImGuiKey_Escape)) glfwSetWindowShouldClose(window, true);
            if (ImGui::IsKeyPressed(ImGuiKey_F, false)) frame();
            if (ImGui::IsKeyPressed(ImGuiKey_RightBracket)) stepCamera(+1);
            if (ImGui::IsKeyPressed(ImGuiKey_LeftBracket)) stepCamera(-1);
        }

        void handleMouse()
        {
            ImGuiIO& io = ImGui::GetIO();
            if (io.WantCaptureMouse) return;

            bool rotating = io.MouseDown[0];
            bool panning = io.MouseDown[1] || io.MouseDown[2];
            bool zooming = io.MouseWheel != 0.0f;

            if ((rotating || panning || zooming) && lookThrough >= 0) {
                // Leave the camera view where it is: orbit around the scene centre.
                lookThrough = -1;
            }

            if (rotating) {
                yaw -= io.MouseDelta.x * 0.006f;
                pitch += io.MouseDelta.y * 0.006f;
                pitch = std::clamp(pitch, -1.55f, 1.55f);
            }
            if (panning) {
                glm::vec3 offset(std::cos(pitch) * std::sin(yaw), std::sin(pitch), std::cos(pitch) * std::cos(yaw));
                glm::vec3 right = glm::normalize(glm::cross(glm::vec3(0, 1, 0), offset));
                glm::vec3 up = glm::cross(offset, right);
                float speed = distance * 0.0015f;
                target -= right * io.MouseDelta.x * speed;
                target += up * io.MouseDelta.y * speed;
            }
            if (zooming) {
                distance *= std::pow(0.88f, io.MouseWheel);
                distance = std::clamp(distance, 0.01f * extent, 50.0f * extent);
            }
        }

        void drawPanel()
        {
            ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
            ImGui::SetNextWindowSize(ImVec2(390, 0), ImGuiCond_FirstUseEver);
            ImGui::Begin("Sparse model viewer");

            int choice = source < 0 ? 0 : source;
            const char* labels[sourceCount];
            for (int i = 0; i < sourceCount; ++i) labels[i] = sources[i].label;
            if (ImGui::Combo("Model", &choice, labels, sourceCount)) {
                load(choice);
            }
            if (ImGui::Button("Reload")) {
                load(choice);
            }
            ImGui::TextWrapped("%s", status.c_str());

            if (source >= 0) {
                ImGui::Separator();
                ImGui::Text("Cameras: %d registered of %d", registeredCameras, static_cast<int>(model.cameras.size()));
                ImGui::Text("Points: %d", static_cast<int>(model.points.size()));
                ImGui::Text("Observations: %d (%.2f per point)", static_cast<int>(observationCount),
                    model.points.empty() ? 0.0 : double(observationCount) / model.points.size());
                ImGui::Text("Mean reprojection error: %.2f px", meanError);
            }

            ImGui::Separator();
            ImGui::SliderFloat("Point size", &pointSize, 1.0f, 12.0f, "%.1f");
            if (ImGui::Checkbox("Colour by reprojection error", &colorByError)) dirty = true;
            if (colorByError) {
                if (ImGui::SliderFloat("Red at (px)", &maxError, 0.25f, 8.0f, "%.2f")) dirty = true;
                ImGui::TextDisabled("blue = 0 px, green, yellow, red = %.2f px or more", maxError);
            }
            if (ImGui::Checkbox("Show cameras", &showCameras)) dirty = true;
            ImGui::SameLine();
            if (ImGui::Checkbox("Camera path", &showPath)) dirty = true;
            if (ImGui::SliderFloat("Camera size", &frustumScale, 0.1f, 5.0f, "%.2f")) dirty = true;

            ImGui::Separator();
            const char* current = lookThrough >= 0 ? model.cameras[lookThrough].name.c_str() : "Free orbit";
            if (ImGui::BeginCombo("Look through", current)) {
                if (ImGui::Selectable("Free orbit", lookThrough < 0)) {
                    lookThrough = -1;
                }
                for (int i = 0; i < static_cast<int>(model.cameras.size()); ++i) {
                    const SparseCamera& camera = model.cameras[i];
                    if (!camera.registered) continue;
                    if (ImGui::Selectable(camera.name.c_str(), lookThrough == i)) {
                        lookThrough = i;
                        selected = i;
                        dirty = true;
                    }
                }
                ImGui::EndCombo();
            }
            if (ImGui::Button("Frame model (F)")) frame();

            ImGui::Separator();
            if (splatCount > 0) {
                ImGui::Checkbox("Show Gaussian splats (mode 10)", &showSplats);
            }
            else {
                ImGui::TextDisabled("Gaussian splats: none loaded");
            }
            ImGui::SameLine();
            if (ImGui::Button("Reload splats")) {
                loadSplats();
                showSplats = splatCount > 0;
            }
            if (splatObjectAvailable) {
                if (ImGui::Checkbox("Include background", &splatsWithBackground)) {
                    loadSplats();
                    showSplats = splatCount > 0;
                    frame();
                }
            }
            ImGui::TextWrapped("%s", splatStatus.c_str());

            ImGui::Separator();
            ImGui::TextDisabled("Left drag: orbit   Right/middle drag: pan");
            ImGui::TextDisabled("Wheel: zoom   F: frame   [ ]: step cameras   Esc: close");
            ImGui::End();
        }

        void render()
        {
            int width = 0, height = 0;
            glfwGetFramebufferSize(window, &width, &height);
            glViewport(0, 0, width, height);

            glClearColor(0.08f, 0.08f, 0.1f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

            if (width == 0 || height == 0 || source < 0) return;

            glm::mat4 view, projection;
            viewMatrices(float(width) / float(height), view, projection);
            glm::mat4 viewProjection = projection * view;

            bool splats = showSplats && splatCount > 0;
            if (splats) {
                renderSplats(view, projection, width, height);
            }

            glUseProgram(program);
            glUniformMatrix4fv(glGetUniformLocation(program, "viewProjection"), 1, GL_FALSE, glm::value_ptr(viewProjection));

            glEnable(GL_DEPTH_TEST);
            glEnable(GL_PROGRAM_POINT_SIZE);

            glUniform1f(glGetUniformLocation(program, "pointSize"), pointSize);
            glUniform1i(glGetUniformLocation(program, "roundPoints"), 1);
            if (!splats) points.draw(GL_POINTS);
            else glDisable(GL_DEPTH_TEST);   // cameras drawn over the splat image

            glUniform1i(glGetUniformLocation(program, "roundPoints"), 0);
            lines.draw(GL_LINES);

            glBindVertexArray(0);
            glUseProgram(0);
        }
    };
}

bool runViewerMode(GLFWwindow* window)
{
    Gpu::setPacing(false);      // the viewer draws every frame at full speed...
    glfwSwapInterval(1);        // ...but never faster than the screen

    glfwSetWindowTitle(window, "Sparse model viewer");
    glfwSetWindowSize(window, 1280, 800);

    // The default window callbacks capture the cursor on click, which would
    // fight the orbit controls. ImGui installs its own on top of these.
    glfwSetMouseButtonCallback(window, nullptr);
    glfwSetCursorPosCallback(window, nullptr);
    glfwSetScrollCallback(window, nullptr);
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();
    ImGui::GetIO().IniFilename = nullptr;   // no imgui.ini from the viewer
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 430");

    {
        Viewer viewer(window);
        viewer.run();
    }

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    glfwDestroyWindow(window);
    glfwTerminate();
    return true;
}
