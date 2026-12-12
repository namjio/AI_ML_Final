import os
from pptx import Presentation
from pptx.util import Inches
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
template_path = r"C:\Users\ashle\Downloads\Assignment_3D_motiondata.pptx"
output_path = os.path.join(ROOT, "data", "report_assets", "Assignment_3D_motiondata_Completed.pptx")

prs = Presentation(template_path)

# Image paths
jitter_img = os.path.join(ROOT, "data", "report_assets", "joint_jitter_timeseries.png")
trajectory_img = os.path.join(ROOT, "data", "report_assets", "before_after_trajectory.png")
gif_path = os.path.join(ROOT, "data", "report_assets", "before_after_comparison.gif")

# Extract first frame of gif as png for Slide 5
slide5_img = os.path.join(ROOT, "data", "report_assets", "before_after_comparison_frame.png")
if os.path.exists(gif_path):
    with Image.open(gif_path) as im:
        im.seek(0)
        im.save(slide5_img, "PNG")

# Slide 2: Data Acquisition & Problem Identification
if len(prs.slides) >= 2 and os.path.exists(jitter_img):
    slide = prs.slides[1]
    left = Inches(4.8)
    top = Inches(2.2)
    width = Inches(4.8)
    slide.shapes.add_picture(jitter_img, left, top, width=width)
    print("✅ Added jitter graph to Slide 2")

# Slide 4: Results & Evaluation (Trajectory Comparison)
if len(prs.slides) >= 4 and os.path.exists(trajectory_img):
    slide = prs.slides[3]
    left = Inches(4.8)
    top = Inches(2.2)
    width = Inches(4.8)
    slide.shapes.add_picture(trajectory_img, left, top, width=width)
    print("✅ Added trajectory comparison to Slide 4")

# Slide 5: Results & Evaluation (3D Skeleton Comparison)
if len(prs.slides) >= 5 and os.path.exists(slide5_img):
    slide = prs.slides[4]
    left = Inches(4.8)
    top = Inches(2.2)
    width = Inches(4.8)
    slide.shapes.add_picture(slide5_img, left, top, width=width)
    print("✅ Added 3D skeleton comparison to Slide 5")

# Save completed presentation
prs.save(output_path)
print(f"\n🎉 Completed presentation successfully generated and saved to:\n{output_path}")
