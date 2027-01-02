#pragma once

#include <string>


//-----------Camera intrinsics---------//

struct Intrinsics
{
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;

    bool valid() const { return fx > 0.0 && fy > 0.0; }

    // K stored row-major: [fx, 0, cx, 0, fy, cy, 0, 0, 1]
    float at(int index) const;
};


//-----------EXIF reader---------//

struct ExifInfo
{
    bool hasFocal35 = false;
    double focal35 = 0.0;       // FocalLengthIn35mmFilm (0xA405), in mm

    bool hasFocal = false;
    double focal = 0.0;         // FocalLength (0x920A), in mm

    int pixelWidth = 0;         // PixelXDimension (0xA002)
    int pixelHeight = 0;        // PixelYDimension (0xA003)

    double focalPlaneXResolution = 0.0;   // 0xA20E, sensor pixels per unit
    int focalPlaneUnit = 0;               // 0xA210: 2 inch, 3 cm, 4 mm, 5 um
};

// Reads the EXIF APP1 segment of a JPEG. Returns false if there is no EXIF or
// if the segment is malformed; individual fields may still be absent.
bool readExif(const std::string& path, ExifInfo& info);

// Focal length as a fraction of the photo's diagonal (35 mm equivalent / 43.27).
// The ratio does not depend on the resolution or on portrait / landscape.
// Returns 0 when the photo has no usable focal length (no EXIF, video frame,
// PNG, or a physical focal length without the sensor's size).
double focalRatioFromExif(const std::string& path, int sourceWidth, int sourceHeight);

// Pinhole K in keypoint coordinates (network resolution), with square source
// pixels and the principal point at the image centre.
Intrinsics intrinsicsFromFocalRatio(double focalRatio, int sourceWidth, int sourceHeight,
    int networkWidth, int networkHeight);
