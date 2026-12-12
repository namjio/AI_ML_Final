import cv2
import os

video_path = r"final_project/data/raw_videos/video_1.mp4"
cap = cv2.VideoCapture(video_path)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Resolution: {width}x{height}, FPS: {fps}, Total Frames: {frames}")
cap.release()
