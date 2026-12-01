#pragma once

#include <vector>

#include "Track.h"

using namespace std;
using namespace cv;

class MultiObjectTracker
{
public:
    void Update(
        const vector<Detection>& detections,
        double deltaTime
    );

    void Draw(Mat& frame);

    size_t GetTrackCount() const;

private:
    vector<Track> tracks;

    int nextTrackId = 1;

    double maxAssociationDistance = 80.0;
    double minIoU = 0.05;
};
