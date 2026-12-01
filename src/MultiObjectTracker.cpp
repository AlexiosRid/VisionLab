
#include "MultiObjectTracker.h"

#include <algorithm>
#include <cmath>


void MultiObjectTracker::Update(
    const std::vector<Detection>& detections,
    double deltaTime
)
{
    std::vector<bool> detectionAssigned(
        detections.size(),
        false
    );

    for (Track& track : tracks)
    {
        cv::Point predictedCenter =
            track.GetPredictedCenter(deltaTime);

        int bestDetectionIndex = -1;

        double bestScore = -1.0;

        for (size_t i = 0; i < detections.size(); i++)
        {
            if (detectionAssigned[i])
                continue;

            const Detection& detection = detections[i];

            double dx =
                predictedCenter.x - detection.center.x;

            double dy =
                predictedCenter.y - detection.center.y;

            double distance = std::sqrt(dx * dx + dy * dy);

            if (distance > maxAssociationDistance)
                continue;

            double iou = track.CalculateIoU(
                detection.boundingBox
            );

            if (iou < minIoU)
                continue;

            double distanceScore =
                1.0 - distance / maxAssociationDistance;

            double score =
                0.6 * distanceScore +
                0.4 * iou;

            if (score > bestScore)
            {
                bestScore = score;
                bestDetectionIndex = static_cast<int>(i);
            }
        }

        if (bestDetectionIndex >= 0)
        {
            detectionAssigned[bestDetectionIndex] = true;

            track.Update(
                &detections[bestDetectionIndex],
                deltaTime
            );
        }
        else
        {
            track.Update(nullptr, deltaTime);
        }
    }

    tracks.erase(
        std::remove_if(
            tracks.begin(),
            tracks.end(),
            [](const Track& track)
            {
                return track.IsExpired();
            }
        ),
        tracks.end()
    );

    for (size_t i = 0; i < detections.size(); i++)
    {
        if (!detectionAssigned[i])
        {
            tracks.emplace_back(
                nextTrackId++,
                detections[i]
            );
        }
    }
}


void MultiObjectTracker::Draw(cv::Mat& frame)
{
    for (Track& track : tracks)
    {
        track.Draw(frame);
    }
}


size_t MultiObjectTracker::GetTrackCount() const
{
    return tracks.size();
}