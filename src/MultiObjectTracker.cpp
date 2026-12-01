#include "MultiObjectTracker.h"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace std;
using namespace cv;

namespace
{
    constexpr double INVALID_COST = 1000000.0;
    constexpr double UNMATCHED_COST = 0.55;

    vector<int> HungarianAlgorithm(
        const vector<vector<double>>& costMatrix
    )
    {
        const int n = static_cast<int>(costMatrix.size());

        if (n == 0)
            return {};

        vector<double> u(n + 1, 0.0);
        vector<double> v(n + 1, 0.0);

        vector<int> p(n + 1, 0);
        vector<int> way(n + 1, 0);

        for (int i = 1; i <= n; i++)
        {
            p[0] = i;

            int j0 = 0;

            vector<double> minValues(n + 1, INVALID_COST);

            vector<bool> used(n + 1, false);

            do
            {
                used[j0] = true;

                int i0 = p[j0];
                int j1 = 0;

                double delta = INVALID_COST;

                for (int j = 1; j <= n; j++)
                {
                    if (used[j])
                        continue;

                    double current = costMatrix[i0 - 1][j - 1] - u[i0] - v[j];

                    if (current < minValues[j])
                    {
                        minValues[j] = current;
                        way[j] = j0;
                    }

                    if (minValues[j] < delta)
                    {
                        delta = minValues[j];
                        j1 = j;
                    }
                }

                for (int j = 0; j <= n; j++)
                {
                    if (used[j])
                    {
                        u[p[j]] += delta;
                        v[j] -= delta;
                    }
                    else
                    {
                        minValues[j] -= delta;
                    }
                }

                j0 = j1;

            } while (p[j0] != 0);

            do
            {
                int j1 = way[j0];

                p[j0] = p[j1];

                j0 = j1;

            } while (j0 != 0);
        }

        vector<int> assignment(n, -1);

        for (int j = 1; j <= n; j++)
        {
            if (p[j] != 0)
            {
                assignment[p[j] - 1] = j - 1;
            }
        }

        return assignment;
    }
}


void MultiObjectTracker::Update(const vector<Detection>& detections, double deltaTime)
{
    const size_t trackCount = tracks.size();
    const size_t detectionCount = detections.size();

    const size_t matrixSize = trackCount + detectionCount;

    vector<bool> detectionAssigned(detectionCount, false);

    if (matrixSize > 0)
    {
        vector<vector<double>> costMatrix(matrixSize, vector<double>(matrixSize, 0.0));

        for (size_t i = 0; i < trackCount; i++)
        {
            Point predictedCenter = tracks[i].GetPredictedCenter(deltaTime);

            for (size_t j = 0; j < detectionCount; j++)
            {
                double dx = predictedCenter.x - detections[j].center.x;

                double dy = predictedCenter.y - detections[j].center.y;

                double distance = sqrt(dx * dx + dy * dy);

                if (distance > maxAssociationDistance)
                {
                    costMatrix[i][j] = INVALID_COST;
                    continue;
                }

                double iou = tracks[i].CalculateIoU(detections[j].boundingBox);

                double distanceCost = distance / maxAssociationDistance;

                double iouCost = 1.0 - iou;

                costMatrix[i][j] = 0.6 * distanceCost + 0.4 * iouCost;
            }

            for (size_t j = detectionCount; j < matrixSize; j++)
            {
                costMatrix[i][j] = UNMATCHED_COST;
            }
        }

        for (size_t i = trackCount; i < matrixSize; i++)
        {
            for (size_t j = 0; j < detectionCount; j++)
            {
                costMatrix[i][j] = UNMATCHED_COST;
            }
        }

        for (size_t i = trackCount; i < matrixSize; i++)
        {
            for (size_t j = detectionCount; j < matrixSize; j++)
            {
                costMatrix[i][j] = 0.0;
            }
        }

        vector<int> assignment = HungarianAlgorithm(costMatrix);

        for (size_t i = 0; i < trackCount; i++)
        {
            int assignedColumn = assignment[i];

            if (assignedColumn >= 0 && static_cast<size_t>(assignedColumn) < detectionCount && costMatrix[i][assignedColumn] < INVALID_COST)
            {
                detectionAssigned[assignedColumn] = true;

                tracks[i].Update(&detections[assignedColumn], deltaTime);
            }
            else
            {
                tracks[i].Update(nullptr, deltaTime);
            }
        }
    }

    tracks.erase(remove_if(tracks.begin(), tracks.end(), [](const Track& track) {return track.IsExpired();}), tracks.end());

    for (size_t i = 0; i < detectionCount; i++)
    {
        if (!detectionAssigned[i])
        {
            tracks.emplace_back(nextTrackId++, detections[i]);
        }
    }
}


void MultiObjectTracker::Draw(Mat& frame)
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
