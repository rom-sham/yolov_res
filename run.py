

import json
from pathlib import Path
import cv2
import numpy as np
from kal import Kalman
from detect_models import VppModel
import argparse



class Run:
    def __init__(self, video_path, config_path="model_set.json"):

        
        with open(config_path, "r", encoding="utf-8") as file:
            self.config = (json.load(file))

        self.base_dir = Path(__file__).resolve().parent




        self.detect = VppModel(self.config)
        self.video_path = video_path
        self.tracks = []
        self.next_track_id = 0




    def box_center(self, box):
        x, y, w, h = box
        return [x + w // 2, y + h // 2]

    def distance(self, p_a, p_b):
        return float(np.linalg.norm(np.array(p_a) - np.array(p_b)))





    def new_kalman(self):
        return Kalman(
            self.config["history_size"],
            self.config["process_noise"],
            self.config["measurement_noise"],
        )

    def match_tracks(self, detections):
        max_distance = self.config.get("track_match_distance", 80)
        matches = []
        used_tracks = set()
        used_detections = set()

        candidates = []
        for track_index, track in enumerate(self.tracks):
            track_center = track.get("center")
            if track_center is None:
                continue
            for detection_index, detection in enumerate(detections):
                class_id, box = detection
                if class_id != track["class"]:
                    continue
                dist = self.distance(track_center, self.box_center(box))
                candidates.append((dist, track_index, detection_index))

        for dist, track_index, detection_index in sorted(candidates, key=lambda item: item[0]):
            if dist > max_distance:
                continue
            if track_index in used_tracks or detection_index in used_detections:
                continue
            matches.append((track_index, detection_index))
            used_tracks.add(track_index)
            used_detections.add(detection_index)

        unmatched_tracks = [
            index for index in range(len(self.tracks)) if index not in used_tracks
        ]
        unmatched_detections = [
            index for index in range(len(detections)) if index not in used_detections
        ]
        return matches, unmatched_tracks, unmatched_detections

    def update_track(self, track, class_id, box):
        center = self.box_center(box)
        track["points"].append(center)
        track["points"] = track["points"][-self.config["history_size"]:]
        new_center = track["kalman"].update(track["points"])
        track["class"] = class_id
        track["box"] = box
        track["center"] = new_center
        track["missed"] = 0
        track["if_track"] = True

    def create_track(self, class_id, box):
        kalman = self.new_kalman()
        center = self.box_center(box)
        track = {
            "id": self.next_track_id,
            "class": class_id,
            "box": box,
            "center": kalman.update([center]),
            "points": [center],
            "kalman": kalman,
            "missed": 0,
            "if_track": True,
        }
        self.next_track_id += 1
        self.tracks.append(track)

    def predict_track(self, track):
        new_center = track["kalman"].update([])
        if new_center is None or track.get("box") is None or track.get("center") is None:
            track["center"] = new_center
            return

        old_center = self.box_center(track["box"])
        dx = new_center[0] - old_center[0]
        dy = new_center[1] - old_center[1]
        x, y, w, h = track["box"]
        track["box"] = [int(x + dx), int(y + dy), int(w), int(h)]
        track["center"] = new_center
        track["missed"] += 1
        track["if_track"] = track.get("if_track", False)

    def visible_tracks(self):
        max_missed = self.config.get("max_missed", self.config["history_size"])
        self.tracks = [
            track
            for track in self.tracks
            if track.get("center") is not None and track.get("missed", 0) <= max_missed
        ]
        return [
            {
                "id": track["id"],
                "class": track["class"],
                "box": track["box"],
                "center": track["center"],
                "if_track": track.get("if_track", False),
                "missed": track.get("missed", 0),
            }
            for track in self.tracks
        ]

    def write(self, fps, frame_size):
        #self.base_dir.parent.mkdir(parents=True, exist_ok=True)
        format = cv2.VideoWriter_fourcc(*"mp4v")
        return cv2.VideoWriter(str(self.config['outpath']), format, fps, frame_size)

    def video(self):
        cap = cv2.VideoCapture(str(self.video_path))

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 25

        writing = self.write(fps, (width, height))

        frame_index = 0

        interval = self.config['detect_interval']


        while True:
            ret, frame = cap.read()
            if not ret:
                break



            real_pred = frame_index % interval == 0

            if real_pred:
                detections = self.detect.predict(frame)
                matches, unmatched_tracks, unmatched_detections = self.match_tracks(detections)

                for track_index, detection_index in matches:
                    class_id, box = detections[detection_index]
                    self.update_track(self.tracks[track_index], class_id, box)

                for track_index in unmatched_tracks:
                    self.predict_track(self.tracks[track_index])

                for detection_index in unmatched_detections:
                    class_id, box = detections[detection_index]
                    self.create_track(class_id, box)

            else:
                for track in self.tracks:
                    self.predict_track(track)

            tracks = self.visible_tracks()
            prewiew = draw_detect(frame, tracks, (0, 255, 255))
            writing.write(prewiew)

            cv2.namedWindow('tracking', cv2.WINDOW_NORMAL)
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

def draw_detect(img, detects, color):
    img = img.copy()
    if detects is None:
        return img

    for detect in detects:
        x, y, w, h = detect['box']
        cx, cy = detect['center']
        thickness = 2 if detect.get("if_track") else 1
        label = f"id:{detect['id']}|ckass:{detect['class']}"
        #if detect.get("missed", 0) > 0:
         #   label += f" p{detect['missed']}"

        cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness)
        cv2.putText(img, label, (x, max(20, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.circle(img, (cx, cy), 4, (0, 0, 255), -1)
    return img


def start():
    return input("Шлях до відео:")

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)

    return parser.parse_args()

def main():
    args = parse_args()
    runner = Run(video_path=args.video)
    runner.video()



if __name__ == "__main__":
    main()
