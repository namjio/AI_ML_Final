import sys
from pathlib import Path
import fitz  # PyMuPDF
from pptx import Presentation

pdf_path = r"C:\Users\ashle\Downloads\AI & Machine Learning_Week_13.pdf"
pptx_path = r"C:\Users\ashle\Downloads\AI & Machine Learning_Week_11_2026.pptx"

print("=== PDF Content ===")
try:
    doc = fitz.open(pdf_path)
    for page_num in range(len(doc)):
        print(f"--- Page {page_num+1} ---")
        print(doc[page_num].get_text())
except Exception as e:
    print("Error reading PDF:", e)

print("\n=== PPTX Content ===")
try:
    prs = Presentation(pptx_path)
    for i, slide in enumerate(prs.slides):
        print(f"--- Slide {i+1} ---")
        for shape in slide.shapes:
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    print(paragraph.text)
except Exception as e:
    print("Error reading PPTX:", e)
