
import json
from pathlib import Path
import cv2
import numpy as np
from rel.kal import Kalman
from detect_models import YoloModel




class Run:
    def __init__(self, video_path, config_path="model_set.json"):

        
        with open(config_path, "r", encoding="utf-8") as file:
            self.config = (json.load(file))

        self.base_dir = Path(__file__).resolve().parent




        self.detect = YoloModel('detect_model.onnx', self.config["img_size"], self.config["normal"], self.config["conf_threshold"], self.config["nms_threshold"], self.config["model_out"], self.config["model_class"])
        self.kalman = Kalman(self.config["history_size"], self.config["process_noise"], self.config["measurement_noise"])
        
        self.video_path = video_path




    def box_center(self, box):
        x, y, w, h = box
        return [x + w // 2, y + h // 2]

    def distance(self, p_a, p_b):
        return float(np.linalg.norm(np.array(p_a) - np.array(p_b)))

    def smooth_point(self, previous, current, alpha):
        if current is None:
            return previous
        if previous is None:
            return current

        px, py = previous
        cx, cy = current
        return [
            int(round(px * (1.0 - alpha) + cx * alpha)),
            int(round(py * (1.0 - alpha) + cy * alpha)),
        ]



    def detect_choice(self, detect, predict=None):
        if not detect:
            return None

        if predict is None:
            return detect[0]

        return min(detect, key=lambda x: self.distance(self.box_center(x[1]), predict))

    def write(self, fps, frame_size):
        #self.base_dir.parent.mkdir(parents=True, exist_ok=True)
        format = cv2.VideoWriter_fourcc(*"mp4v")
        return cv2.VideoWriter(str(self.config['output_path']), format, fps, frame_size)

    def video(self):
        cap = cv2.VideoCapture(str(self.video_path))

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 25

        writing = self.write(fps, (width, height))

        t_id = None
        points = []
        old_center = None
        frame_index = 0

        interval = self.config['detect_interval']
        center_smoothing = self.config["center_smoothing"]
        last_box = None
        last_class = None
        stable_center = None


        while True:
            ret, frame = cap.read()
            if not ret:
                break



            real_pred = frame_index % interval == 0

            if real_pred:
                pred = self.detect.predict(frame)
                detection = self.detect_choice(pred, old_center)



                if detection is not None:
                    class1, box = detection
                    center = self.box_center(box)
                    points.append(center)
                    points = points[-self.config["history_size"]:]
                    new_center = self.kalman.update(points)
                    old_center = new_center
                    last_box = box
                    last_class = class1

                    if t_id is None:
                        t_id = 0

                    track = {"id": t_id, "class": class1, "box": box, "center": new_center}
                else:
                    new_center = self.kalman.update([])
                    track = None


            else:
                new_center = self.kalman.update([])
                old_center = new_center
                if new_center is not None and last_box is not None:
                    old_box_center = self.box_center(last_box)
                    dx = new_center[0] - old_box_center[0]
                    dy = new_center[1] - old_box_center[1]

                    x, y, w, h = last_box
                    pred_box = [x + dx, y + dy, w, h]

                    track = {"id": t_id, "class": last_class, "box": pred_box, "center": new_center}

                else:
                    track = None

            stable_center = self.smooth_point(stable_center, new_center, center_smoothing)

            if stable_center is not None:
                norm_frame, h_matrix = self.stab.stabilize(frame, stable_center)
            else:
                norm_frame = frame
                h_matrix = np.eye(3, dtype=np.float32)

            prewiew = self.draw(norm_frame.copy(), track, stable_center, h_matrix)
            writing.write(prewiew)


            cv2.imshow("tracking", prewiew)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            frame_index += 1
            if frame_index % 30 == 0:
                print(f"Кадр: {frame_index}")

        cap.release()
        writing.release()
        
        #cv2.destroyAllWindows()

    def draw(self, frame, track, new_center, h_matrix):
        if track is not None:
            x, y, w, h = self.transform_box(track["box"], h_matrix)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (60, 220, 60), 2)
            cv2.putText(frame, f"id {track['id']} cls {track['class']}", (x, max(0, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 220, 60), 2, cv2.LINE_AA)

        if new_center is not None:
            cx, cy = self.transform_point(new_center, h_matrix)
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

        dx = int(round(h_matrix[0, 2]))
        dy = int(round(h_matrix[1, 2]))

        self.draw_shift_indicator(frame, dx, dy)

        return frame

def start():
    return input("Шлях до відео:")


def main():
    video_path = start()
    runner = Run(video_path=video_path)
    runner.video()


if __name__ == "__main__":
    main()
