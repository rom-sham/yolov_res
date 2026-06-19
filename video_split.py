import cv2
import os
import argparse

def extract_frames(video_path):
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    output_dir = video_name
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_path = os.path.join(
            output_dir,
            f"frame_{frame_id:06d}.jpg"
        )
        cv2.imwrite(frame_path, frame)
        frame_id += 1
    cap.release()
    print(f"Збережео {frame_id} кадрів у папку '{output_dir}'")

def par_arg():
    parse = argparse.ArgumentParser("Video to frame")
    parse.add_argument("--video")
    return parse.parse_args()

if __name__ == "__main__":
    args = par_arg()
    video_file = args.video
    extract_frames(video_file)