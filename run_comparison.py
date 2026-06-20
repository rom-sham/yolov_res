import argparse
import cv2
import json
from detect_models import YoloModel, VppModel


def video(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

    cap.release()
    return frames

def draw_detect(img, detect, color):
    img = img.copy()

    for class_id, box in detect:
        x, y, w, h = box
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        cv2.putText(img, str(class_id), (x, max(20, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    return img


def parse_args(config):
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)

    return parser.parse_args()


def main():
    

    with open('model_set.json', 'r', encoding='utf8') as f:
        config = json.load(f)

    args = parse_args(config)

    frames = video(args.video)
    if len(frames) == 0:
        print("no frames")
        return

    v_model = VppModel(config)
    x_model = YoloModel(config)

    index = 0

    while True:
        frame = frames[index]

        v_detect = v_model.predict(frame)
        x_detect = x_model.predict(frame)

        v_frame = draw_detect(frame, v_detect, (0, 255, 255))
        x_frame = draw_detect(frame, x_detect, (0, 255, 0))

        cv2.putText(v_frame, f"V++ frame {index + 1}/{len(frames)}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(x_frame, f"YOLOX frame {index + 1}/{len(frames)}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.namedWindow('V++', cv2.WINDOW_NORMAL)
        cv2.namedWindow('YOLOX', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('V++', 800, 600)
        cv2.resizeWindow('YOLOX', 800, 600)

        cv2.imshow("V++", v_frame)
        cv2.imshow("YOLOX", x_frame)
        

        key = cv2.waitKey(0)

        if key == ord("q") or key == 27:
            break
        if key == ord("n") or key == 32:
            index += 1


        if index < 0:
            index = 0
        if index >= len(frames):
            index = len(frames) - 1

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
