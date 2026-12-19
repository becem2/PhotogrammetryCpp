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
};

// Reads the EXIF APP1 segment of a JPEG. Returns false if there is no EXIF or
// if the segment is malformed; individual fields may still be absent.
bool readExif(const std::string& path, ExifInfo& info);

// Builds a pinhole K from the EXIF data and the decoded image size.
//
// FocalLengthIn35mmFilm is preferred: f = (f35 / 43.27) * diagonalPixels.
// If only the physical focal length is present it is treated as a full-frame
// focal length (wrong for crop sensors). Source pixels are assumed square and
// the principal point is the image centre.
//
// scaleX / scaleY convert source pixels to the coordinate system of the stored
// keypoints (network resolution): networkWidth / sourceWidth and
// networkHeight / sourceHeight.
bool intrinsicsFromExif(const std::string& path, int sourceWidth, int sourceHeight,
    double scaleX, double scaleY, Intrinsics& intrinsics);
