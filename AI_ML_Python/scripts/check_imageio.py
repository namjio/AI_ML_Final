import imageio
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
video_path = os.path.join(ROOT, "data", "raw_videos", "video_1.mp4")
print("Path:", video_path)

try:
    reader = imageio.get_reader(video_path)
    meta = reader.get_meta_data()
    print("Meta:", meta)
    print("FPS:", meta.get('fps'))
    print("Size:", meta.get('size'))
    count = 0
    for im in reader:
        count += 1
    print("Total frames read:", count)
    reader.close()
except Exception as e:
    print("Error with imageio:", e)
