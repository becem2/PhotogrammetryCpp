#pragma once

#include <string>


// What the video file says about itself and the camera that took it.
struct VideoInfo
{
    int width = 0;              // as displayed (after rotation)
    int height = 0;
    int rotation = 0;           // clockwise degrees needed to show it upright: 0, 90, 180, 270
    double fps = 0.0;           // frame rate stored in the file
    double duration = 0.0;      // seconds
    std::string codec;          // H264, HEVC, ...
    bool hdr = false;

    // Camera data, when the camera wrote it (MP4 / MOV)
    std::string make;
    std::string model;
    double focal35 = 0.0;       // 35 mm equivalent focal length in mm
    double captureFps = 0.0;    // real capture rate of a slow-motion clip
};


namespace Video
{
    // "4K", "1080p", ... from the frame size
    std::string resolutionName(int width, int height);

    // Lets every mode take videos. `input` is a photo folder, a video file, or a
    // folder with videos (and photos). When there is a video, its sharpest frames
    // are saved as JPEGs in Settings::videoFrameFolder, together with the photos,
    // and `input` is changed to that folder. Frames of an unchanged input are reused.
    // Without videos nothing happens. Returns false when no video could be read.
    bool prepareInput(std::string& input);
}
