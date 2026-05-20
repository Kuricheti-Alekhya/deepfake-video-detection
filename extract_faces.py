import os
import cv2
import random
import time
import gc
from mtcnn import MTCNN

VIDEO_PATH = "videos/FaceForensics++_C23"
DATASET_PATH = "dataset"

IMG_SIZE = 224     # Reduced from 299 for stability
FRAMES_PER_VIDEO = 5   # Reduced for stability
TRAIN_SPLIT = 0.8

detector = MTCNN()

def get_all_videos(folder):
    videos = []
    for root, _, files in os.walk(folder):
        for file in files:
            if file.endswith(".mp4"):
                videos.append(os.path.join(root, file))
    return videos

def extract(video_list, label, split):
    save_path = os.path.join(DATASET_PATH, split, label)
    os.makedirs(save_path, exist_ok=True)

    print(f"\nExtracting {split.upper()} - {label.upper()}")
    print(f"Total videos: {len(video_list)}")

    for idx, video_path in enumerate(video_list):
        print(f"Processing {idx+1}/{len(video_list)}")

        cap = cv2.VideoCapture(video_path)
        video_name = os.path.splitext(os.path.basename(video_path))[0]

        frame_count = 0
        saved = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % 15 == 0:  # Skip more frames (lighter load)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                faces = detector.detect_faces(rgb)

                if len(faces) > 0:
                    x, y, w, h = faces[0]['box']
                    x, y = max(0, x), max(0, y)

                    face = frame[y:y+h, x:x+w]
                    face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))

                    filename = f"{video_name}_{saved}.jpg"
                    cv2.imwrite(os.path.join(save_path, filename), face)

                    saved += 1

            frame_count += 1
            if saved >= FRAMES_PER_VIDEO:
                break

        cap.release()

        # Force memory cleanup
        gc.collect()

if __name__ == "__main__":
    real_videos = get_all_videos(os.path.join(VIDEO_PATH, "original"))
    fake_videos = get_all_videos(os.path.join(VIDEO_PATH, "Deepfakes"))

    random.shuffle(real_videos)
    random.shuffle(fake_videos)

    split_r = int(len(real_videos) * TRAIN_SPLIT)
    split_f = int(len(fake_videos) * TRAIN_SPLIT)

    extract(real_videos[:split_r], "real", "train")
    extract(fake_videos[:split_f], "fake", "train")
    extract(real_videos[split_r:], "real", "val")
    extract(fake_videos[split_f:], "fake", "val")

    print("Dataset Created Successfully")