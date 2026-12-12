import imageio
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
video_path = os.path.join(ROOT, "data", "raw_videos", "video_1.mp4")

reader = imageio.get_reader(video_path)
for i, im in enumerate(reader):
    if i in [30, 90, 150]:
        out_img = os.path.join(ROOT, "data", "report_assets", f"frame_{i}.png")
        imageio.imwrite(out_img, im)
        print(f"Saved {out_img}, shape: {im.shape}")
reader.close()
