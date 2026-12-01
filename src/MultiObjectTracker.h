#pragma once

#include <vector>

#include "Track.h"

class MultiObjectTracker
{
public:
    void Update(
        const std::vector<Detection>& detections,
        double deltaTime
    );

    void Draw(cv::Mat& frame);

    size_t GetTrackCount() const;

private:
    std::vector<Track> tracks;

    int nextTrackId = 1;

    double maxAssociationDistance = 80.0;
    double minIoU = 0.05;
};
