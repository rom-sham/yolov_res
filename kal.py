import cv2
import numpy as np


class Kalman:
    def __init__(self, history_size=10, process_noise=1e-2, measurement_noise=1e-1):
        self.history_size = history_size
        self.kalman = cv2.KalmanFilter(4, 2)
        self.kalman.transitionMatrix = np.array(
            [
                [1, 0, 1, 0],
                [0, 1, 0, 1],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.float32,
        )
        self.kalman.measurementMatrix = np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
            ],
            dtype=np.float32,
        )
        self.kalman.processNoiseCov = np.eye(4, dtype=np.float32) * process_noise
        self.kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * measurement_noise
        self.kalman.errorCovPost = np.eye(4, dtype=np.float32)

        self.initialized = False

    def init(self, points):
        x, y = points[-1]
        vx, vy = self._velocity(points)
        self.kalman.statePost = np.array([[x], [y], [vx], [vy]], dtype=np.float32)
        self.initialized = True

    def predict(self):
        if not self.initialized:
            return None

        prediction = self.kalman.predict()
        return self._state_to_point(prediction)

    def update(self, points):
        points = self._prepare_points(points)
        if len(points) == 0:
            return self.predict()

        if not self.initialized:
            self.init(points)
            return self._state_to_point(self.kalman.statePost)

        self.kalman.predict()
        measurement = np.array(points[-1], dtype=np.float32).reshape(2, 1)
        corrected = self.kalman.correct(measurement)

        vx, vy = self._velocity(points)
        self.kalman.statePost[2, 0] = vx
        self.kalman.statePost[3, 0] = vy

        return self._state_to_point(corrected)

    def _prepare_points(self, points):
        if points is None:
            return []

        points = list(points)[-self.history_size :]
        return [self._point_to_float(point) for point in points]

    def _velocity(self, points):
        if len(points) < 2:
            return 0.0, 0.0

        first_x, first_y = points[0]
        last_x, last_y = points[-1]
        frames = len(points) - 1
        return (last_x - first_x) / frames, (last_y - first_y) / frames

    def _point_to_float(self, point):
        if len(point) != 2:
            raise ValueError("point must be [x, y]")
        return float(point[0]), float(point[1])

    def _state_to_point(self, state):
        return [int(round(state[0, 0])), int(round(state[1, 0]))]
