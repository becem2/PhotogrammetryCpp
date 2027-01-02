#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <Windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <mferror.h>
#include <wrl/client.h>

#include "Video.h"
#include "Settings.h"
#include "Function.h"
#include "stb_image_write.h"

#define GLFW_INCLUDE_NONE
#include <glfw3.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <vector>

#pragma comment(lib, "mfplat.lib")
#pragma comment(lib, "mfreadwrite.lib")
#pragma comment(lib, "mfuuid.lib")
#pragma comment(lib, "ole32.lib")


namespace
{
    namespace fs = std::filesystem;
    using Microsoft::WRL::ComPtr;

    constexpr double kTicksPerSecond = 1e7;       // Media Foundation counts in 100 ns
    constexpr int kFormatVersion = 1;             // part of the manifest: raise it when extraction changes

    // Automatic number of frames: 2 per second, within these limits. Matching
    // compares every pair, so its time grows with the square of the frame count.
    constexpr double kAutoFramesPerSecond = 2.0;
    constexpr int kAutoMinFrames = 40;
    constexpr int kAutoMaxFrames = 120;


    std::string lower(std::string text)
    {
        for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return text;
    }

    // path::string() throws on characters outside the system code page
    std::string display(const fs::path& path)
    {
        const std::wstring wide = path.wstring();
        const int size = WideCharToMultiByte(CP_ACP, 0, wide.data(), static_cast<int>(wide.size()), nullptr, 0, nullptr, nullptr);
        std::string text(static_cast<size_t>(std::max(size, 0)), '\0');
        WideCharToMultiByte(CP_ACP, 0, wide.data(), static_cast<int>(wide.size()), text.data(), size, nullptr, nullptr);
        return text;
    }

    bool isVideo(const fs::path& path)
    {
        static const std::set<std::string> extensions = {
            ".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".wmv", ".mts", ".m2ts", ".ts", ".3gp", ".mpg", ".mpeg" };
        return extensions.count(lower(display(path.extension()))) > 0;
    }

    bool isPhoto(const fs::path& path)
    {
        const std::string e = lower(display(path.extension()));
        return e == ".jpg" || e == ".jpeg" || e == ".png" || e == ".bmp";
    }


    //-----------Camera data in MP4 / MOV files---------//

    // The file is a tree of boxes: 32-bit size, 4-letter type, content.
    class Mp4Reader
    {
    public:
        explicit Mp4Reader(const fs::path& path) : file(path, std::ios::binary)
        {
            std::error_code error;
            size = fs::file_size(path, error);
            if (error) size = 0;
        }

        void read(VideoInfo& info)
        {
            walk(0, size, info, 0);
        }

    private:
        std::ifstream file;
        uint64_t size = 0;

        bool bytes(uint64_t offset, void* out, size_t count)
        {
            file.clear();
            file.seekg(static_cast<std::streamoff>(offset));
            file.read(static_cast<char*>(out), static_cast<std::streamsize>(count));
            return static_cast<bool>(file);
        }

        static uint32_t big32(const unsigned char* p)
        {
            return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
        }

        // Reads one box header; content is [body, end).
        bool box(uint64_t offset, uint64_t limit, std::string& type, uint64_t& body, uint64_t& end)
        {
            unsigned char header[16];
            if (offset + 8 > limit || !bytes(offset, header, 8)) return false;

            uint64_t length = big32(header);
            type.assign(reinterpret_cast<char*>(header + 4), 4);
            body = offset + 8;

            if (length == 1) {
                if (!bytes(offset + 8, header + 8, 8)) return false;
                length = (uint64_t(big32(header + 8)) << 32) | big32(header + 12);
                body = offset + 16;
            }
            else if (length == 0) {
                length = limit - offset;
            }

            if (length < body - offset || length > limit - offset) return false;
            end = offset + length;
            return true;
        }

        std::string text(uint64_t body, uint64_t end)
        {
            std::string value(static_cast<size_t>(std::min<uint64_t>(end - body, 256)), '\0');
            if (value.empty() || !bytes(body, value.data(), value.size())) return {};
            std::string clean;
            for (char c : value) if (static_cast<unsigned char>(c) >= 32 && static_cast<unsigned char>(c) < 127) clean += c;
            return clean;
        }

        void walk(uint64_t begin, uint64_t end, VideoInfo& info, int depth)
        {
            std::string type;
            uint64_t body = 0, next = 0;

            for (uint64_t at = begin; depth < 4 && box(at, end, type, body, next); at = next) {
                if (type == "moov" || type == "udta" || type == "trak") {
                    walk(body, next, info, depth + 1);
                }
                else if (type == "meta") {
                    readMeta(body, next, info);
                }
                else if (type == "\xA9mak" && info.make.empty() && next - body > 4) {
                    info.make = text(body + 4, next);       // 16-bit length + language first
                }
                else if (type == "\xA9mod" && info.model.empty() && next - body > 4) {
                    info.model = text(body + 4, next);
                }
            }
        }

        // "keys" lists the names; "ilst" holds one item per key (its type is the 1-based index).
        void readMeta(uint64_t begin, uint64_t end, VideoInfo& info)
        {
            std::string type;
            uint64_t body = 0, next = 0;

            // MP4 puts 4 bytes of version and flags first, QuickTime does not
            unsigned char probe[8] = {};
            if (end - begin >= 8 && bytes(begin, probe, 8) && std::memcmp(probe + 4, "hdlr", 4) != 0) begin += 4;

            std::vector<std::string> keys;

            for (uint64_t at = begin; box(at, end, type, body, next); at = next) {
                if (type == "keys") {
                    unsigned char head[8];
                    if (next - body < 8 || !bytes(body, head, 8)) continue;
                    uint64_t entry = body + 8;
                    std::string space;
                    uint64_t nameBegin = 0, nameEnd = 0;
                    for (uint32_t i = 0; i < std::min(big32(head + 4), 1000u) && box(entry, next, space, nameBegin, nameEnd); i++) {
                        keys.push_back(text(nameBegin, nameEnd));
                        entry = nameEnd;
                    }
                }
                else if (type == "ilst") {
                    std::string item;
                    uint64_t itemBody = 0, itemEnd = 0;
                    for (uint64_t entry = body; box(entry, next, item, itemBody, itemEnd); entry = itemEnd) {
                        const uint32_t index = big32(reinterpret_cast<const unsigned char*>(item.data()));
                        std::string data;
                        uint64_t dataBody = 0, dataEnd = 0;
                        if (index >= 1 && index <= keys.size() && box(itemBody, itemEnd, data, dataBody, dataEnd)
                            && data == "data" && dataEnd - dataBody > 8) {
                            useValue(keys[index - 1], dataBody, dataEnd, info);
                        }
                    }
                }
            }
        }

        static bool endsWith(const std::string& s, const char* tail)
        {
            const size_t n = std::strlen(tail);
            return s.size() >= n && s.compare(s.size() - n, n, tail) == 0;
        }

        void useValue(const std::string& key, uint64_t body, uint64_t end, VideoInfo& info)
        {
            if (endsWith(key, ".make") || endsWith(key, ".manufacturer")) info.make = text(body + 8, end);
            else if (endsWith(key, ".model")) info.model = text(body + 8, end);
            else if (endsWith(key, "focal_length.35mm_equivalent")) info.focal35 = number(body, end);
            else if (endsWith(key, "capture.fps")) info.captureFps = number(body, end);
        }

        double number(uint64_t body, uint64_t end)
        {
            unsigned char raw[16] = {};
            const size_t count = static_cast<size_t>(std::min<uint64_t>(end - body, 16));
            if (count < 9 || !bytes(body, raw, count)) return 0.0;

            const uint32_t type = big32(raw) & 0xFFFFFF;
            const size_t length = count - 8;
            double value = 0.0;

            if (type == 1) {
                value = std::atof(text(body + 8, end).c_str());
            }
            else if (type == 23 && length == 4) {
                const uint32_t bits = big32(raw + 8);
                float f = 0.0f;
                std::memcpy(&f, &bits, 4);
                value = f;
            }
            else if (type == 24 && length == 8) {
                const uint64_t bits = (uint64_t(big32(raw + 8)) << 32) | big32(raw + 12);
                std::memcpy(&value, &bits, 8);
            }
            else {      // big-endian integer
                uint64_t v = 0;
                for (size_t i = 0; i < length; i++) v = (v << 8) | raw[8 + i];
                value = static_cast<double>(v);
            }
            return std::isfinite(value) && value > 0.0 && value < 100000.0 ? value : 0.0;
        }
    };


    //-----------Media Foundation---------//

    struct MediaFoundation
    {
        bool com = false;
        bool ready = false;

        MediaFoundation()
        {
            com = SUCCEEDED(CoInitializeEx(nullptr, COINIT_MULTITHREADED));     // fails harmlessly when GLFW did it
            ready = SUCCEEDED(MFStartup(MF_VERSION, MFSTARTUP_LITE));
        }
        ~MediaFoundation()
        {
            if (ready) MFShutdown();
            if (com) CoUninitialize();
        }
        MediaFoundation(const MediaFoundation&) = delete;
        MediaFoundation& operator=(const MediaFoundation&) = delete;
    };


    // One decoded picture: NV12 (brightness plane + half-size colour plane), rows tightly packed.
    struct Picture
    {
        int width = 0, height = 0;
        std::vector<unsigned char> luma, chroma;
    };


    // Decodes a video from start to end.
    class Decoder
    {
    public:
        VideoInfo info;

        bool open(const fs::path& path)
        {
            // Plain decoding first. 10-bit (HDR) video needs the converter to become 8-bit.
            if (!openReader(path, false) && !openReader(path, true)) return false;

            info.duration = 0.0;
            PROPVARIANT value;
            PropVariantInit(&value);
            if (SUCCEEDED(reader->GetPresentationAttribute(static_cast<DWORD>(MF_SOURCE_READER_MEDIASOURCE), MF_PD_DURATION, &value))
                && value.vt == VT_UI8) {
                info.duration = static_cast<double>(value.uhVal.QuadPart) / kTicksPerSecond;
            }
            PropVariantClear(&value);
            return true;
        }

        // Next frame, or false at the end. The buffer stays locked only inside `use`.
        template <typename Use>
        bool next(double& seconds, Use use)
        {
            for (;;) {
                DWORD flags = 0;
                LONGLONG time = 0;
                ComPtr<IMFSample> sample;

                if (FAILED(reader->ReadSample(kStream, 0, nullptr, &flags, &time, &sample))) {
                    failed = true;
                    return false;
                }
                if (flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED) {
                    if (!readLayout()) { failed = true; return false; }
                }
                if (sample) {
                    seconds = static_cast<double>(time) / kTicksPerSecond;
                    ComPtr<IMFMediaBuffer> buffer;
                    if (FAILED(sample->ConvertToContiguousBuffer(&buffer))) { failed = true; return false; }
                    if (!withPixels(buffer.Get(), use)) { failed = true; return false; }
                    return true;
                }
                if (flags & (MF_SOURCE_READERF_ENDOFSTREAM | MF_SOURCE_READERF_ERROR)) {
                    failed = (flags & MF_SOURCE_READERF_ERROR) != 0;
                    return false;
                }
            }
        }

        bool failed = false;
        int codedWidth = 0, codedHeight = 0;                        // size of the buffer
        int cropX = 0, cropY = 0, cropWidth = 0, cropHeight = 0;    // visible part of it
        bool fullRange = false;
        double kr = 0.2126, kb = 0.0722;                            // colour matrix (BT.709)

        Picture copy(const unsigned char* data, int stride) const
        {
            Picture picture;
            picture.width = cropWidth & ~1;
            picture.height = cropHeight & ~1;
            picture.luma.resize(static_cast<size_t>(picture.width) * picture.height);
            picture.chroma.resize(picture.luma.size() / 2);

            const unsigned char* chroma = data + static_cast<size_t>(stride) * codedHeight;
            for (int y = 0; y < picture.height; y++) {
                std::memcpy(&picture.luma[static_cast<size_t>(y) * picture.width],
                    data + static_cast<size_t>(cropY + y) * stride + cropX, picture.width);
            }
            for (int y = 0; y < picture.height / 2; y++) {
                std::memcpy(&picture.chroma[static_cast<size_t>(y) * picture.width],
                    chroma + static_cast<size_t>(cropY / 2 + y) * stride + (cropX & ~1), picture.width);
            }
            return picture;
        }

    private:
        static constexpr DWORD kStream = static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM);
        ComPtr<IMFSourceReader> reader;

        bool openReader(const fs::path& path, bool converter)
        {
            reader.Reset();
            ComPtr<IMFAttributes> attributes;
            if (FAILED(MFCreateAttributes(&attributes, 1))) return false;
            if (converter) attributes->SetUINT32(MF_SOURCE_READER_ENABLE_ADVANCED_VIDEO_PROCESSING, TRUE);
            if (FAILED(MFCreateSourceReaderFromURL(path.c_str(), attributes.Get(), &reader))) return false;

            reader->SetStreamSelection(static_cast<DWORD>(MF_SOURCE_READER_ALL_STREAMS), FALSE);
            if (FAILED(reader->SetStreamSelection(kStream, TRUE))) return false;

            ComPtr<IMFMediaType> native;
            if (FAILED(reader->GetNativeMediaType(kStream, 0, &native))) return false;

            GUID subtype = {};
            native->GetGUID(MF_MT_SUBTYPE, &subtype);
            info.codec = codecName(subtype);

            UINT32 numerator = 0, denominator = 0;
            if (SUCCEEDED(MFGetAttributeRatio(native.Get(), MF_MT_FRAME_RATE, &numerator, &denominator)) && denominator > 0) {
                info.fps = static_cast<double>(numerator) / denominator;
            }

            const UINT32 transfer = MFGetAttributeUINT32(native.Get(), MF_MT_TRANSFER_FUNCTION, 0);
            info.hdr = transfer == MFVideoTransFunc_2084 || transfer == MFVideoTransFunc_HLG;
            nativeRotation = static_cast<int>(MFGetAttributeUINT32(native.Get(), MF_MT_VIDEO_ROTATION, 0));
            UINT32 nativeWidth = 0, nativeHeight = 0;
            MFGetAttributeSize(native.Get(), MF_MT_FRAME_SIZE, &nativeWidth, &nativeHeight);
            nativeLandscape = nativeWidth >= nativeHeight;
            nativeMatrix = MFGetAttributeUINT32(native.Get(), MF_MT_YUV_MATRIX, 0);
            nativeRange = MFGetAttributeUINT32(native.Get(), MF_MT_VIDEO_NOMINAL_RANGE, 0);

            ComPtr<IMFMediaType> output;
            if (FAILED(MFCreateMediaType(&output))) return false;
            output->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
            output->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_NV12);
            if (FAILED(reader->SetCurrentMediaType(kStream, nullptr, output.Get()))) return false;
            return readLayout();
        }

        int nativeRotation = 0;
        bool nativeLandscape = true;
        UINT32 nativeMatrix = 0, nativeRange = 0;

        bool readLayout()
        {
            ComPtr<IMFMediaType> type;
            if (FAILED(reader->GetCurrentMediaType(kStream, &type))) return false;

            UINT32 w = 0, h = 0;
            if (FAILED(MFGetAttributeSize(type.Get(), MF_MT_FRAME_SIZE, &w, &h)) || w < 2 || h < 2) return false;
            codedWidth = static_cast<int>(w);
            codedHeight = static_cast<int>(h);
            cropX = cropY = 0;
            cropWidth = codedWidth;
            cropHeight = codedHeight;

            // 1080p is decoded as 1088 lines; the aperture is the real picture
            MFVideoArea area = {};
            if (SUCCEEDED(type->GetBlob(MF_MT_MINIMUM_DISPLAY_APERTURE, reinterpret_cast<UINT8*>(&area), sizeof(area), nullptr))
                && area.Area.cx > 0 && area.Area.cy > 0 && area.OffsetX.value >= 0 && area.OffsetY.value >= 0
                && area.OffsetX.value + area.Area.cx <= codedWidth && area.OffsetY.value + area.Area.cy <= codedHeight) {
                cropX = area.OffsetX.value;
                cropY = area.OffsetY.value;
                cropWidth = area.Area.cx;
                cropHeight = area.Area.cy;
            }

            const UINT32 range = MFGetAttributeUINT32(type.Get(), MF_MT_VIDEO_NOMINAL_RANGE, nativeRange);
            fullRange = range == MFNominalRange_0_255;

            UINT32 matrix = MFGetAttributeUINT32(type.Get(), MF_MT_YUV_MATRIX, nativeMatrix);
            if (matrix == 0) matrix = std::min(cropWidth, cropHeight) >= 720 ? MFVideoTransferMatrix_BT709 : MFVideoTransferMatrix_BT601;
            if (matrix == MFVideoTransferMatrix_BT601) { kr = 0.299; kb = 0.114; }
            else if (matrix == MFVideoTransferMatrix_BT2020_10 || matrix == MFVideoTransferMatrix_BT2020_12) { kr = 0.2627; kb = 0.0593; }
            else { kr = 0.2126; kb = 0.0722; }

            // The converter may already have turned the picture upright
            int rotation = nativeRotation;
            if ((rotation == 90 || rotation == 270) && (cropWidth >= cropHeight) != nativeLandscape) rotation = 0;

            info.rotation = rotation;       // Media Foundation counts the clockwise turn that is still needed
            const bool swap = rotation == 90 || rotation == 270;
            info.width = (swap ? cropHeight : cropWidth) & ~1;
            info.height = (swap ? cropWidth : cropHeight) & ~1;
            return true;
        }

        template <typename Use>
        bool withPixels(IMFMediaBuffer* buffer, Use use)
        {
            const size_t rows = static_cast<size_t>(codedHeight) + codedHeight / 2;
            BYTE* data = nullptr;
            DWORD length = 0;

            ComPtr<IMF2DBuffer> buffer2D;
            LONG pitch = 0;
            if (SUCCEEDED(buffer->QueryInterface(IID_PPV_ARGS(&buffer2D))) && SUCCEEDED(buffer2D->Lock2D(&data, &pitch))) {
                const bool ok = pitch >= codedWidth;
                if (ok) use(data, static_cast<int>(pitch));
                buffer2D->Unlock2D();
                return ok;
            }

            if (FAILED(buffer->Lock(&data, nullptr, &length))) return false;
            const bool ok = length >= rows * codedWidth;
            if (ok) use(data, codedWidth);
            buffer->Unlock();
            return ok;
        }

        static std::string codecName(const GUID& subtype)
        {
            if (subtype == MFVideoFormat_H264) return "H.264";
            if (subtype == MFVideoFormat_HEVC || subtype == MFVideoFormat_HEVC_ES) return "HEVC (H.265)";
            const char* c = reinterpret_cast<const char*>(&subtype.Data1);
            std::string name;
            for (int i = 0; i < 4; i++) if (std::isalnum(static_cast<unsigned char>(c[i]))) name += c[i];
            return name.empty() ? "unknown" : name;
        }
    };


    //-----------Frames---------//

    // Mean squared Laplacian of the brightness: motion blur and bad focus lower it.
    double sharpness(const Decoder& d, const unsigned char* data, int stride)
    {
        const int step = std::max(1, std::max(d.cropWidth, d.cropHeight) / 640);
        const int r = std::max(1, step / 2);
        double sum = 0.0;
        size_t count = 0;

        for (int y = d.cropY + r; y < d.cropY + d.cropHeight - r; y += step) {
            const unsigned char* row = data + static_cast<size_t>(y) * stride;
            const unsigned char* up = row - static_cast<size_t>(r) * stride;
            const unsigned char* down = row + static_cast<size_t>(r) * stride;
            for (int x = d.cropX + r; x < d.cropX + d.cropWidth - r; x += step) {
                const int v = 4 * row[x] - row[x - r] - row[x + r] - up[x] - down[x];
                sum += static_cast<double>(v) * v;
                count++;
            }
        }
        return count > 0 ? sum / static_cast<double>(count) : 0.0;
    }


    // NV12 -> upright RGB
    std::vector<unsigned char> toRgb(const Picture& p, const Decoder& d, int& width, int& height)
    {
        const int rotation = d.info.rotation;
        const bool swap = rotation == 90 || rotation == 270;
        width = swap ? p.height : p.width;
        height = swap ? p.width : p.height;

        const double yScale = d.fullRange ? 1.0 : 255.0 / 219.0;
        const double cScale = d.fullRange ? 1.0 : 255.0 / 224.0;
        const double yOffset = d.fullRange ? 0.0 : 16.0;
        const double kg = 1.0 - d.kr - d.kb;
        const float rv = static_cast<float>(2.0 * (1.0 - d.kr) * cScale);
        const float bu = static_cast<float>(2.0 * (1.0 - d.kb) * cScale);
        const float gu = static_cast<float>(-2.0 * (1.0 - d.kb) * d.kb / kg * cScale);
        const float gv = static_cast<float>(-2.0 * (1.0 - d.kr) * d.kr / kg * cScale);

        auto byte = [](float v) { return static_cast<unsigned char>(std::clamp(v + 0.5f, 0.0f, 255.0f)); };

        std::vector<unsigned char> rgb(static_cast<size_t>(width) * height * 3);
        for (int y = 0; y < p.height; y++) {
            for (int x = 0; x < p.width; x++) {
                const float luma = static_cast<float>((p.luma[static_cast<size_t>(y) * p.width + x] - yOffset) * yScale);
                const unsigned char* c = &p.chroma[static_cast<size_t>(y / 2) * p.width + (x & ~1)];
                const float u = c[0] - 128.0f, v = c[1] - 128.0f;

                int ox = x, oy = y;
                if (rotation == 90) { ox = p.height - 1 - y; oy = x; }
                else if (rotation == 180) { ox = p.width - 1 - x; oy = p.height - 1 - y; }
                else if (rotation == 270) { ox = y; oy = p.width - 1 - x; }

                unsigned char* out = &rgb[(static_cast<size_t>(oy) * width + ox) * 3];
                out[0] = byte(luma + rv * v);
                out[1] = byte(luma + gu * u + gv * v);
                out[2] = byte(luma + bu * u);
            }
        }
        return rgb;
    }


    void printInfo(const fs::path& path, const VideoInfo& info)
    {
        std::ostringstream text;
        text << std::fixed;
        text << "\nVideo: " << display(path.filename()) << "\n";
        text << "  Resolution : " << info.width << " x " << info.height << " (" << Video::resolutionName(info.width, info.height) << ")";
        if (info.rotation != 0) text << ", turned upright by " << info.rotation << " degrees";
        text << "\n  Frame rate : " << std::setprecision(2) << info.fps << " fps\n";
        if (info.captureFps > info.fps * 1.05) {
            text << "  Slow motion: captured at " << info.captureFps << " fps\n";
        }
        text << "  Length     : " << std::setprecision(1) << info.duration << " s, about "
            << std::llround(info.duration * info.fps) << " frames\n";
        text << "  Codec      : " << info.codec << (info.hdr ? ", HDR (colours may look pale)" : "") << "\n";
        text << "  Camera     : ";
        if (info.make.empty() && info.model.empty()) text << "not stored in the file\n";
        else text << info.make << (info.make.empty() || info.model.empty() ? "" : " ") << info.model << "\n";
        if (info.focal35 > 0.0) {
            text << "  Lens       : " << std::setprecision(1) << info.focal35
                << " mm (35 mm equivalent). Stabilisation crops the picture, so the focal length is\n"
                << "               still estimated from the frames; use --focal35 to force a value.\n";
        }
        std::cout << text.str() << std::flush;
    }


    int frameTarget(const VideoInfo& info, size_t videoCount)
    {
        const double total = info.duration * info.fps;
        double wanted = 0.0;
        if (Settings::videoFrames > 0) wanted = Settings::videoFrames;
        else if (Settings::videoFps > 0.0) wanted = info.duration * Settings::videoFps;
        else {
            const double most = std::max(kAutoMinFrames, kAutoMaxFrames / static_cast<int>(std::max<size_t>(videoCount, 1)));
            wanted = std::clamp(info.duration * kAutoFramesPerSecond, static_cast<double>(kAutoMinFrames), most);
        }
        if (total >= 1.0) wanted = std::min(wanted, total);
        return std::max(1, static_cast<int>(std::lround(wanted)));
    }


    // Splits the video in `target` equal time slices and saves the sharpest frame of each.
    bool extractFrames(Decoder& decoder, const std::string& prefix, int target, std::vector<fs::path>& written)
    {
        const double fps = decoder.info.fps > 0.0 ? decoder.info.fps : 30.0;
        const double slice = decoder.info.duration > 0.0 ? decoder.info.duration / target : 0.5;

        // Of a long slice only about 12 frames are compared; the first and last
        // 15% are left out so that neighbouring slices do not pick the same moment.
        const int stride = std::max(1, static_cast<int>(slice * fps * 0.7 / 12.0));

        Picture best;
        double bestScore = -1.0, bestTime = 0.0;
        long long current = 0;
        long long decoded = 0;
        double firstTime = -1.0, lastTime = 0.0;
        bool ok = true;
        int lastPercent = -1;

        auto flush = [&]() {
            if (bestScore < 0.0) return;
            int width = 0, height = 0;
            const std::vector<unsigned char> rgb = toRgb(best, decoder, width, height);
            std::ostringstream name;
            name << prefix << "_" << std::setw(6) << std::setfill('0') << std::llround(bestTime * fps) << ".jpg";
            const fs::path file = fs::path(Settings::videoFrameFolder) / name.str();
            if (stbi_write_jpg(file.string().c_str(), width, height, 3, rgb.data(), 95) == 0) {
                std::cout << "ERROR: could not write " << file.string() << std::endl;
                ok = false;
            }
            else {
                written.push_back(file);
            }
            bestScore = -1.0;
        };

        double time = 0.0;
        for (;;) {
            const bool more = decoder.next(time, [&](const unsigned char* data, int rowStride) {
                if (firstTime < 0.0) firstTime = time;
                lastTime = time;
                const double t = time - firstTime;
                const long long index = std::clamp<long long>(static_cast<long long>(t / slice), 0, decoder.info.duration > 0.0 ? target - 1 : 1000000);

                if (index != current) {
                    flush();
                    current = index;
                }

                const double inside = t / slice - static_cast<double>(index);
                const bool central = inside >= 0.15 && inside <= 0.85;

                // A slice always keeps some frame, even when none falls in its middle
                if (bestScore < 0.0 || (central && decoded % stride == 0)) {
                    const double score = central ? sharpness(decoder, data, rowStride) : 0.0;
                    if (score > bestScore) {
                        best = decoder.copy(data, rowStride);
                        bestScore = score;
                        bestTime = t;
                    }
                }
            });
            if (!more || !ok) break;

            decoded++;
            if (decoded % 8 == 0) glfwPollEvents();     // keep the window responsive
            if (decoder.info.duration > 0.0) {
                const int percent = std::min(100, static_cast<int>(100.0 * time / decoder.info.duration)) / 10 * 10;
                if (percent != lastPercent) {
                    std::cout << "  reading " << percent << "%, " << written.size() << " frames kept" << std::endl;
                    lastPercent = percent;
                }
            }
        }
        flush();

        if (decoder.failed) std::cout << "WARNING: the video stopped decoding at " << time << " s (damaged file?)" << std::endl;
        if (decoded == 0) return false;

        if (decoded > 1 && lastTime > firstTime) {
            const double measured = static_cast<double>(decoded - 1) / (lastTime - firstTime);
            std::cout << "  Decoded " << decoded << " frames; measured frame rate " << std::fixed << std::setprecision(2)
                << measured << " fps" << (std::abs(measured - fps) > 0.02 * fps ? " (variable frame rate)" : "")
                << std::defaultfloat << std::endl;
        }
        std::cout << "  Kept the sharpest " << written.size() << " frames, about one every " << std::fixed << std::setprecision(2)
            << slice << " s" << std::defaultfloat << std::endl;
        return ok && !written.empty();
    }


    //-----------ffmpeg fallback---------//

    // Formats Windows has no decoder for are converted once by ffmpeg, when it is installed.
    bool convertWithFfmpeg(const fs::path& video, const fs::path& output)
    {
        wchar_t program[MAX_PATH] = {};
        if (SearchPathW(nullptr, L"ffmpeg.exe", nullptr, MAX_PATH, program, nullptr) == 0) return false;

        std::cout << "  Windows cannot decode this file: converting it with ffmpeg first..." << std::endl;

        // Started directly, not through a shell; a Windows file name cannot contain quotes
        std::wstring command = L"\"" + std::wstring(program) + L"\" -nostdin -y -loglevel error -i \"" + fs::absolute(video).wstring()
            + L"\" -map 0:v:0 -c:v libx264 -preset veryfast -crf 14 -pix_fmt yuv420p \"" + fs::absolute(output).wstring() + L"\"";

        STARTUPINFOW startup = {};
        startup.cb = sizeof(startup);
        PROCESS_INFORMATION process = {};
        if (!CreateProcessW(program, command.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &startup, &process)) return false;

        while (WaitForSingleObject(process.hProcess, 50) == WAIT_TIMEOUT) glfwPollEvents();
        DWORD code = 1;
        GetExitCodeProcess(process.hProcess, &code);
        CloseHandle(process.hThread);
        CloseHandle(process.hProcess);
        return code == 0;
    }


    //-----------Manifest---------//

    // Describes the input and the settings: unchanged = the frames can be reused.
    std::string describe(const std::vector<fs::path>& videos, const std::vector<fs::path>& photos)
    {
        std::ostringstream text;
        text << "version " << kFormatVersion << " frames " << Settings::videoFrames << " fps " << Settings::videoFps << "\n";
        for (const auto* list : { &videos, &photos }) {
            for (const fs::path& path : *list) {
                std::error_code error;
                const auto size = fs::file_size(path, error);
                const auto time = fs::last_write_time(path, error).time_since_epoch().count();
                text << display(fs::absolute(path)) << " | " << size << " | " << time << "\n";
            }
        }
        return text.str();
    }

    std::string safeStem(const fs::path& path)
    {
        std::string name;
        for (char c : display(path.stem())) {
            const bool plain = static_cast<unsigned char>(c) < 128 && (std::isalnum(static_cast<unsigned char>(c)) || c == '-');
            name += plain ? c : '-';
        }
        if (name.size() > 40) name.resize(40);
        return name.empty() ? "video" : name;
    }
}


std::string Video::resolutionName(int width, int height)
{
    const int shortSide = std::min(width, height);
    const int longSide = std::max(width, height);

    if (longSide >= 7600) return "8K";
    if (longSide >= 5000) return "5K";
    if (longSide >= 3800) return "4K";
    if (longSide >= 2600) return "2.7K";
    if (shortSide >= 1440) return "1440p";
    if (shortSide >= 1080) return "1080p Full HD";
    if (shortSide >= 720) return "720p HD";
    return std::to_string(shortSide) + "p";
}


bool Video::prepareInput(std::string& input)
{
    std::error_code error;
    const fs::path source(input);

    if (isVideo(source) && !fs::exists(source, error)) {
        std::cout << "ERROR: video '" << input << "' does not exist" << std::endl;
        return false;
    }

    std::vector<fs::path> videos, photos;
    if (fs::is_regular_file(source, error)) {
        if (!isVideo(source)) {
            std::cout << "ERROR: '" << input << "' is not a video or a folder" << std::endl;
            return false;
        }
        videos.push_back(source);
    }
    else if (fs::is_directory(source, error)) {
        for (const auto& entry : fs::directory_iterator(source, error)) {
            if (!entry.is_regular_file(error)) continue;
            if (isVideo(entry.path())) videos.push_back(entry.path());
            else if (isPhoto(entry.path())) photos.push_back(entry.path());
        }
        std::sort(videos.begin(), videos.end());
        std::sort(photos.begin(), photos.end());
    }

    if (videos.empty()) return true;        // photos only: nothing to do

    const fs::path folder(Settings::videoFrameFolder);
    if (fs::equivalent(source, folder, error)) {
        std::cout << "ERROR: put videos in another folder than " << Settings::videoFrameFolder << std::endl;
        return false;
    }

    std::cout << "\n=============== Video Input ===============" << std::endl;
    std::cout << videos.size() << " video(s) and " << photos.size() << " photo(s) in '" << input << "'" << std::endl;

    // ---------Reuse the frames of an unchanged input---------
    const fs::path manifest = folder / "manifest.txt";
    const std::string description = describe(videos, photos);
    {
        std::ifstream file(manifest, std::ios::binary);
        std::stringstream content;
        content << file.rdbuf();
        const std::string text = content.str();
        if (text.compare(0, description.size(), description) == 0) {
            bool complete = text.size() > description.size();
            std::istringstream names(text.substr(description.size()));
            size_t count = 0;
            for (std::string name; std::getline(names, name); count++) complete = complete && fs::exists(folder / name, error);
            if (complete) {
                std::cout << "Reusing the " << count << " pictures already in " << Settings::videoFrameFolder << std::endl;
                input = Settings::videoFrameFolder;
                return true;
            }
        }
    }

    if (!Function::createDirectory(Settings::videoFrameFolder)) return false;

    // This folder only holds what this function wrote for an earlier input
    std::vector<fs::path> old;
    for (const auto& entry : fs::directory_iterator(folder, error)) {
        if (entry.is_regular_file(error)) old.push_back(entry.path());
    }
    for (const fs::path& path : old) fs::remove(path, error);


    // ---------Videos---------
    MediaFoundation mediaFoundation;
    if (!mediaFoundation.ready) {
        std::cout << "ERROR: Windows Media Foundation is not available (Windows N needs the Media Feature Pack)" << std::endl;
        return false;
    }

    std::vector<fs::path> pictures;
    std::set<std::string> prefixes;
    size_t failures = 0;

    for (const fs::path& video : videos) {
        std::string prefix = safeStem(video);
        for (int n = 2; !prefixes.insert(lower(prefix)).second; n++) prefix = safeStem(video) + "-" + std::to_string(n);

        const fs::path converted = folder / "converted.mp4";
        std::vector<fs::path> frames;
        bool done = false;
        {
            Decoder decoder;
            bool opened = decoder.open(video);
            if (!opened && convertWithFfmpeg(video, converted)) {
                opened = decoder.open(converted);
                decoder.info.codec = "converted to H.264 by ffmpeg";
            }
            if (opened) {
                Mp4Reader(video).read(decoder.info);
                printInfo(video, decoder.info);
                done = extractFrames(decoder, prefix, frameTarget(decoder.info, videos.size()), frames);
            }
        }
        fs::remove(converted, error);

        if (!done) {
            std::cout << "ERROR: could not read '" << display(video.filename())
                << "'. Convert it to an H.264 MP4, or install ffmpeg." << std::endl;
            failures++;
        }
        pictures.insert(pictures.end(), frames.begin(), frames.end());
    }

    if (pictures.empty()) return false;


    // ---------Photos next to the videos---------
    for (const fs::path& photo : photos) {
        const fs::path target = folder / photo.filename();
        fs::create_hard_link(photo, target, error);                 // no second copy on the same drive
        if (error) fs::copy_file(photo, target, fs::copy_options::overwrite_existing, error);
        if (error) std::cout << "WARNING: could not use '" << display(photo.filename()) << "': " << error.message() << std::endl;
        else pictures.push_back(target);
    }


    // Saved features belong to the pictures that had these names before
    for (const fs::path& picture : pictures) {
        fs::path features = fs::path(Settings::featureFolder) / picture.stem();
        features += "_superpoint.bin";
        fs::remove(features, error);
    }

    if (failures == 0) {
        std::ofstream file(manifest, std::ios::binary);
        file << description;
        for (const fs::path& picture : pictures) file << display(picture.filename()) << "\n";
    }

    std::cout << "\n" << pictures.size() << " pictures for the pipeline in " << Settings::videoFrameFolder << std::endl;
    std::cout << "===========================================" << std::endl;

    input = Settings::videoFrameFolder;
    return true;
}
