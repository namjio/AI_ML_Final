import sys
from pptx import Presentation

path = r"C:\Users\ashle\OneDrive\새 폴더\OneDrive\바탕 화면\Assignment_3D_motiondata(과제).pptx"

try:
    prs = Presentation(path)
    print(f"Total slides: {len(prs.slides)}")
    for i, slide in enumerate(prs.slides):
        print(f"\n--- Slide {i+1} ---")
        for s_idx, shape in enumerate(slide.shapes):
            if shape.has_text_frame:
                print(f"  [Text]: {shape.text_frame.text}")
            if shape.shape_type == 13:
                print("  [Image/Picture exists]")
except Exception as e:
    print("Error reading PPTX:", e)
