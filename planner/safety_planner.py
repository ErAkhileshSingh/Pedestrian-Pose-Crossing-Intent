# safety_planner.py
import numpy as np

class SafetyPlanner:
    def __init__(self, safe_distance=120):
        self.safe_distance = safe_distance      # pixels
        self.TTC_stop = 1.5                     # seconds
        self.TTC_slow = 3.0                     # seconds

    def compute_distance(self, p1, p2):
        return np.linalg.norm(np.array(p1) - np.array(p2))

    def compute_ttc(self, dist, speed):
        if speed <= 0:
            return float("inf")
        return dist / speed

    def compute_risk(self, past_points, predicted_points):
        """
        past_points: list of [cx,cy]  (raw pixel coordinates)
        predicted_points: np.array of shape (pred_len, 2) or list
        """
        if len(past_points) < 2:
            return "SAFE"

        cx_prev, cy_prev = past_points[-2]
        cx_now, cy_now = past_points[-1]
        speed = self.compute_distance([cx_prev, cy_prev], [cx_now, cy_now])

        if predicted_points is None or len(predicted_points) == 0:
            return "SAFE"

        TTC_list = []
        dist_list = []
        for p in predicted_points:
            dist = self.compute_distance([cx_now, cy_now], p)
            TTC = self.compute_ttc(dist, speed)
            TTC_list.append(TTC)
            dist_list.append(dist)

        min_TTC = min(TTC_list)
        min_dist = min(dist_list)

        if min_TTC < self.TTC_stop:
            return "STOP"
        elif min_TTC < self.TTC_slow:
            return "SLOW"
        elif min_dist < self.safe_distance:
            return "CAUTION"
        else:
            return "SAFE"
