import sys
from pptx import Presentation

template_path = r"C:\Users\ashle\Downloads\Assignment_3D_motiondata.pptx"
prs = Presentation(template_path)

for i, slide in enumerate(prs.slides):
    print(f"\n=== Slide {i+1} Shapes ===")
    for s_idx, shape in enumerate(slide.shapes):
        print(f"  Shape {s_idx}: name={shape.name}, type={shape.shape_type}")
        if shape.has_text_frame:
            print(f"    Text: {shape.text_frame.text[:50]}...")
