
import json
from pathlib import Path
import cv2
import numpy as np
from rel.kal import Kalman
from detect_models import VppModel




class Run:
    def __init__(self, video_path, config_path="model_set.json"):

        
        with open(config_path, "r", encoding="utf-8") as file:
            self.config = (json.load(file))

        self.base_dir = Path(__file__).resolve().parent

        self.detect = VppModel(self.config)
        self.kalman = Kalman(self.config)
        
        self.video_path = video_path




    def box_center(self, box):
        x, y, w, h = box
        return [x + w // 2, y + h // 2]

    def distance(self, p_a, p_b):
        return float(np.linalg.norm(np.array(p_a) - np.array(p_b)))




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
        
        last_box = None
        last_class = None
        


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
                    print("Kalman prediction:", new_center)
                    old_center = new_center
                    if new_center is not None and last_box is not None:
                        old_box_center = self.box_center(last_box)
                        dx = new_center[0] - old_box_center[0]
                        dy = new_center[1] - old_box_center[1]

                        x, y, w, h = last_box
                        pred_box = [x + dx, y + dy, w, h]
                        #stable_center = self.smooth_point(stable_center, new_center, center_smoothing)
                        track = {"id": t_id, "class": last_class, "box": pred_box, "center": new_center}
                    else:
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

            #stable_center = self.smooth_point(stable_center, new_center, center_smoothing)


            prewiew = self.draw(norm_frame.copy(), track, stable_center, h_matrix)
            writing.write(prewiew)


            cv2.namedWindow('tracking', cv2.INDOW_NORMAL)
            cv2.resizeWindow('tracking', 800, 600)
            cv2.imshow("tracking", prewiew)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            frame_index += 1
            if frame_index % 30 == 0:
                print(f"Кадр: {frame_index}")

        cap.release()
        writing.release()
        
        #cv2.destroyAllWindows()

def draw_detect(img, detect, color):
    img = img.copy()
    print(detect)
    if detect is not None:
        x, y, w, h = detect['box']
        cx, cy = detect['center']
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        cv2.putText(img, str(detect['class']), (x, max(20, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(img, str(detect['id']), (x, max(0, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        cv2.circle(img, (cx, cy), 4, (0, 0, 255), -1)
    return img

def start():
    return input("Шлях до відео:")


def main():
    video_path = start()
    runner = Run(video_path=video_path)
    runner.video()


if __name__ == "__main__":
    main()
