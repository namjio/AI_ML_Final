import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
output_path = os.path.join(ROOT, "data", "report_assets", "Assignment_3D_motiondata_Completed.pptx")

if os.path.exists(output_path):
    prs = Presentation(output_path)
else:
    template_path = r"C:\Users\ashle\Downloads\Assignment_3D_motiondata.pptx"
    prs = Presentation(template_path)

# Let's inspect text boxes and update text for slides 2, 3, 4, 5
# Slide 2 Text
if len(prs.slides) >= 2:
    slide2 = prs.slides[1]
    # Find or update text boxes on slide 2
    for shape in slide2.shapes:
        if shape.has_text_frame and shape.name != "슬라이드 번호 개체 틀 1":
            tf = shape.text_frame
            # Check what's currently inside
            text = tf.text
            if "Extract 3D motion data" in text or "Data Acquisition" in text:
                tf.text = "• 데이터 추출: 'L을가져가_1.mp4' 영상에서 p1_create_raw_keypoints.py를 통해 MediaPipe BlazePose 3D 키포인트(33개 관절 랜드마크, 좌표 구조 (T, 33, 3))를 추출함.\n• 문제점 파악: joint_jitter_timeseries.png 참고. Raw 좌표 시계열에서 관절 미세 떨림(jitter) 및 프레임 26·62·86 부근의 급격한 스파이크(튀는 값)가 발생함을 확인."
                for p in tf.paragraphs:
                    p.font.size = Pt(13)

# Slide 3 Text
if len(prs.slides) >= 3:
    slide3 = prs.slides[2]
    for shape in slide3.shapes:
        if shape.has_text_frame and shape.name != "슬라이드 번호 개체 틀 1":
            tf = shape.text_frame
            text = tf.text
            if "Apply the provided" in text or "Post-Processing" in text:
                tf.text = "• 기본 후처리 적용 (p1_2_post_processing.py): 양발(33개 중 31, 32번)의 y값 최솟값을 기준으로 지면(Ground Level = 0)을 정렬하고, 땅 아래로 파고드는 음수 영역을 클리핑(Clamping)함.\n• 추가 개선 (Bonus): 프레임 간 이동 평균 필터(Moving Average / Convolution smoothing)를 적용하여 고주파 떨림(Jitter)을 완화하고 모션의 부드러움을 향상시킴."
                for p in tf.paragraphs:
                    p.font.size = Pt(13)

# Slide 4 Text
if len(prs.slides) >= 4:
    slide4 = prs.slides[3]
    for shape in slide4.shapes:
        if shape.has_text_frame and shape.name != "슬라이드 번호 개체 틀 1":
            tf = shape.text_frame
            text = tf.text
            if "Compare the motion" in text or "Results & Evaluation" in text:
                tf.text = "• 궤적 전후 비교: before_after_trajectory.png 참고. Raw(빨간 점선) 대비 Post-Processed(파란 실선)에서 급격한 스파이크와 노이즈가 효과적으로 억제되고 궤적이 부드럽게 정돈됨.\n• 보정 및 관찰 포인트: 지면 보정(Ground Corrected)으로 높이(Y) 기준이 바닥(0)에 정확히 정렬되었으며, 스무딩 적용 구간에서 국소적인 변화가 반영됨."
                for p in tf.paragraphs:
                    p.font.size = Pt(13)

# Slide 5 Text
if len(prs.slides) >= 5:
    slide5 = prs.slides[4]
    for shape in slide5.shapes:
        if shape.has_text_frame and shape.name != "슬라이드 번호 개체 틀 1":
            tf = shape.text_frame
            text = tf.text
            if "Compare the motion" in text or "Results & Evaluation" in text:
                tf.text = "• 3D 모션/시각화 비교: 제공된 3D 비교 GIF(before_after_comparison.gif)를 통해 3D 공간에서의 골격 흔들림 감소와 지면 정렬 상태를 직관적으로 확인 가능.\n• 한계점 및 확장: 과도한 스무딩 적용 시 빠른 동작의 순발력이 뭉개질 수 있는 한계가 존재하며, 추후 Unity 시각화(BlazePose.unity) 연동으로 확장 가능."
                for p in tf.paragraphs:
                    p.font.size = Pt(13)

prs.save(output_path)
print(f"🎉 Updated PPTX with exact user text requirements saved to:\n{output_path}")
