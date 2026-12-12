import sys
from pptx import Presentation

template_path = r"C:\Users\ashle\Downloads\Assignment_3D_motiondata.pptx"

try:
    prs = Presentation(template_path)
    print(f"Total slides: {len(prs.slides)}")
    for i, slide in enumerate(prs.slides):
        print(f"\n--- Slide {i+1} ---")
        for shape in slide.shapes:
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    print(f"  [Text]: {paragraph.text}")
            if shape.shape_type == 13:  # Picture shape type
                print("  [Picture Placeholder / Image exists]")
except Exception as e:
    print("Error reading PPTX template:", e)
