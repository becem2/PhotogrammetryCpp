#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "Exif.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>


namespace
{
    uint16_t readU16(const unsigned char* p, bool little)
    {
        if (little) return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
        return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
    }

    uint32_t readU32(const unsigned char* p, bool little)
    {
        if (little) {
            return static_cast<uint32_t>(p[0])
                | (static_cast<uint32_t>(p[1]) << 8)
                | (static_cast<uint32_t>(p[2]) << 16)
                | (static_cast<uint32_t>(p[3]) << 24);
        }
        return (static_cast<uint32_t>(p[0]) << 24)
            | (static_cast<uint32_t>(p[1]) << 16)
            | (static_cast<uint32_t>(p[2]) << 8)
            | static_cast<uint32_t>(p[3]);
    }

    size_t typeSize(uint16_t type)
    {
        switch (type) {
            case 1: case 2: case 6: case 7: return 1;   // BYTE, ASCII, UNDEFINED
            case 3: case 8: return 2;                   // SHORT, SSHORT
            case 4: case 9: case 11: return 4;          // LONG, SLONG, FLOAT
            case 5: case 10: case 12: return 8;         // RATIONAL, SRATIONAL, DOUBLE
            default: return 0;
        }
    }

    double entryValue(const unsigned char* tiff, size_t tiffSize,
        const unsigned char* entry, bool little)
    {
        const uint16_t type = readU16(entry + 2, little);
        const uint32_t count = readU32(entry + 4, little);
        const size_t unit = typeSize(type);

        if (unit == 0 || count == 0) return 0.0;

        const size_t bytes = unit * static_cast<size_t>(count);
        const unsigned char* data = nullptr;

        if (bytes <= 4) {
            data = entry + 8;
        } else {
            const uint32_t offset = readU32(entry + 8, little);
            if (static_cast<size_t>(offset) + bytes > tiffSize) return 0.0;
            data = tiff + offset;
        }

        if (data + unit > tiff + tiffSize) return 0.0;

        switch (type) {
            case 1: return static_cast<double>(data[0]);
            case 3: return static_cast<double>(readU16(data, little));
            case 4: return static_cast<double>(readU32(data, little));
            case 5: {
                const uint32_t numerator = readU32(data, little);
                const uint32_t denominator = readU32(data + 4, little);
                return denominator != 0 ? static_cast<double>(numerator) / denominator : 0.0;
            }
            case 8: return static_cast<double>(static_cast<int16_t>(readU16(data, little)));
            case 9: return static_cast<double>(static_cast<int32_t>(readU32(data, little)));
            case 10: {
                const int32_t numerator = static_cast<int32_t>(readU32(data, little));
                const int32_t denominator = static_cast<int32_t>(readU32(data + 4, little));
                return denominator != 0 ? static_cast<double>(numerator) / denominator : 0.0;
            }
            case 11: {
                const uint32_t bits = readU32(data, little);
                float value = 0.0f;
                std::memcpy(&value, &bits, sizeof(float));
                return static_cast<double>(value);
            }
            default: return 0.0;
        }
    }

    void parseIFD(const unsigned char* tiff, size_t tiffSize, uint32_t offset,
        bool little, ExifInfo& info, int depth)
    {
        if (depth > 4) return;
        if (static_cast<size_t>(offset) + 2 > tiffSize) return;

        const uint16_t count = readU16(tiff + offset, little);
        const size_t entryBase = static_cast<size_t>(offset) + 2;

        if (entryBase + static_cast<size_t>(count) * 12 + 4 > tiffSize) return;

        uint32_t exifSubIFD = 0;

        for (uint16_t i = 0; i < count; i++) {
            const unsigned char* entry = tiff + entryBase + static_cast<size_t>(i) * 12;
            const uint16_t tag = readU16(entry, little);
            const double value = entryValue(tiff, tiffSize, entry, little);

            switch (tag) {
                case 0x8769: exifSubIFD = static_cast<uint32_t>(value); break;
                case 0x920A: info.focal = value; info.hasFocal = value > 0.0; break;
                case 0xA405: info.focal35 = value; info.hasFocal35 = value > 0.0; break;
                case 0xA002: info.pixelWidth = static_cast<int>(value); break;
                case 0xA003: info.pixelHeight = static_cast<int>(value); break;
                case 0xA20E: info.focalPlaneXResolution = value; break;
                case 0xA210: info.focalPlaneUnit = static_cast<int>(value); break;
                default: break;
            }
        }

        if (exifSubIFD != 0) {
            parseIFD(tiff, tiffSize, exifSubIFD, little, info, depth + 1);
        }
    }
}


float Intrinsics::at(int index) const
{
    const float values[9] = {
        static_cast<float>(fx), 0.0f, static_cast<float>(cx),
        0.0f, static_cast<float>(fy), static_cast<float>(cy),
        0.0f, 0.0f, 1.0f
    };
    return values[index];
}


bool readExif(const std::string& path, ExifInfo& info)
{
    std::ifstream file(path, std::ios::binary);

    if (!file.is_open()) return false;

    file.seekg(0, std::ios::end);
    const std::streamsize fileSize = file.tellg();
    file.seekg(0, std::ios::beg);

    if (fileSize < 4) return false;

    std::vector<unsigned char> bytes(static_cast<size_t>(fileSize));
    file.read(reinterpret_cast<char*>(bytes.data()), fileSize);

    if (bytes[0] != 0xFF || bytes[1] != 0xD8) return false;

    size_t position = 2;

    while (position + 4 <= bytes.size()) {
        if (bytes[position] != 0xFF) { position++; continue; }

        while (position < bytes.size() && bytes[position] == 0xFF) position++;
        if (position >= bytes.size()) break;

        const unsigned char marker = bytes[position++];

        // Standalone markers and the compressed image data end the header scan.
        if (marker == 0xD8 || marker == 0xD9 || marker == 0xDA || marker == 0x01) break;
        if (marker >= 0xD0 && marker <= 0xD7) continue;

        if (position + 2 > bytes.size()) break;

        const size_t length = (static_cast<size_t>(bytes[position]) << 8) | bytes[position + 1];

        if (length < 2 || position + length > bytes.size()) break;

        if (marker == 0xE1) {
            const unsigned char* segment = bytes.data() + position + 2;
            const size_t segmentLength = length - 2;

            static const char signature[6] = { 'E', 'x', 'i', 'f', '\0', '\0' };

            if (segmentLength >= 8 &&
                std::equal(signature, signature + 6, segment)) {

                const unsigned char* tiff = segment + 6;
                const size_t tiffSize = segmentLength - 6;

                if (tiffSize < 8) return false;

                const bool little = (tiff[0] == 'I' && tiff[1] == 'I');
                const bool big = (tiff[0] == 'M' && tiff[1] == 'M');

                if (!little && !big) return false;

                if (readU16(tiff + 2, little) != 42) return false;

                const uint32_t ifd0 = readU32(tiff + 4, little);
                info = ExifInfo();

                parseIFD(tiff, tiffSize, ifd0, little, info, 0);
                return true;
            }
        }

        position += length;
    }

    return false;
}


double focalRatioFromExif(const std::string& path, int sourceWidth, int sourceHeight)
{
    ExifInfo info;

    if (sourceWidth <= 0 || sourceHeight <= 0 || !readExif(path, info)) return 0.0;

    // The 35 mm equivalent is defined on the diagonal (43.27 mm), which also
    // holds for 4:3 and 16:9 sensors.
    if (info.hasFocal35) return info.focal35 / 43.2666;

    // Physical focal length: only usable with the sensor's pixel density.
    // Assuming a full-frame sensor instead would be wrong by 1.5x (APS-C) to
    // 7x (phones), so without the density the focal length counts as unknown.
    double unit = 0.0;   // millimetres
    switch (info.focalPlaneUnit) {
        case 2: unit = 25.4; break;
        case 3: unit = 10.0; break;
        case 4: unit = 1.0; break;
        case 5: unit = 0.001; break;
        default: break;
    }

    if (info.hasFocal && info.focalPlaneXResolution > 0.0 && unit > 0.0 && info.pixelWidth > 0 && info.pixelHeight > 0) {
        const double pixels = info.focal * info.focalPlaneXResolution / unit;
        return pixels / std::hypot(static_cast<double>(info.pixelWidth), static_cast<double>(info.pixelHeight));
    }

    return 0.0;
}


Intrinsics intrinsicsFromFocalRatio(double focalRatio, int sourceWidth, int sourceHeight,
    int networkWidth, int networkHeight)
{
    const double w = static_cast<double>(sourceWidth);
    const double h = static_cast<double>(sourceHeight);
    const double focalPixels = focalRatio * std::hypot(w, h);

    // Square source pixels; the network image is scaled per axis.
    Intrinsics intrinsics;
    intrinsics.fx = focalPixels * networkWidth / w;
    intrinsics.fy = focalPixels * networkHeight / h;

    // Keypoints are integer pixel indices (pixel centres), so the image
    // centre sits half a pixel before size / 2.
    intrinsics.cx = 0.5 * networkWidth - 0.5;
    intrinsics.cy = 0.5 * networkHeight - 0.5;

    return intrinsics;
}
