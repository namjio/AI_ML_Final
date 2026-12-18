"""Write the report into slides 3-6 of the existing template."""

import shutil
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

REPO = Path(__file__).resolve().parents[2]
BLANK = Path(r"C:\Users\ashle\AppData\Local\Temp\Final_Project_Report_Template_blank.pptx")
TEMPLATE = REPO / "templates" / "Final_Project_Report_Template.pptx"
OUTPUT = REPO / "templates" / "Final_Project_Report.pptx"
ASSET = REPO / "templates" / "assets"

BLUE = RGBColor(0x00, 0x6C, 0xB8)
DARK = RGBColor(0x45, 0x45, 0x45)
FONT = "맑은 고딕"


def style_run(run, size, color, bold):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    r_pr = run._r.get_or_add_rPr()
    for tag in ("latin", "ea", "cs"):
        element = r_pr.find(qn(f"a:{tag}"))
        if element is None:
            element = etree.SubElement(r_pr, qn(f"a:{tag}"))
        element.set("typeface", FONT)


def add_sentences(slide, x, y, w, h, sentences, size=16):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame
    frame.word_wrap = True
    for index, text in enumerate(sentences):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.space_after = Pt(8)
        paragraph.level = 0
        run = paragraph.add_run()
        run.text = text
        style_run(run, size, DARK, False)
    return shape


def add_heading(slide, x, y, w, text):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(0.36))
    frame = shape.text_frame
    frame.word_wrap = True
    run = frame.paragraphs[0].add_run()
    run.text = text
    style_run(run, 18, BLUE, True)
    return shape


def build():
    shutil.copyfile(BLANK, TEMPLATE)
    prs = Presentation(TEMPLATE)

    # Page 3. Dataset.
    slide = prs.slides[2]
    add_heading(slide, 0.55, 1.40, 12.2, "문제와 라벨")
    add_sentences(
        slide, 0.55, 1.82, 12.2, 1.35,
        [
            "본 과제는 도수체조 동작을 골격 좌표만으로 구분하는 것입니다.",
            "클래스는 1번 다리 운동, 3번 목 운동, 5번 옆구리 운동입니다. 아래 그림은 각 클래스의 관절입니다.",
            "영상 파일 하나가 한 동작이고, 그 파일 안의 프레임은 모두 같은 라벨을 가집니다.",
        ],
        size=16,
    )
    add_heading(slide, 0.55, 3.25, 12.2, "데이터 획득과 구성")
    add_sentences(
        slide, 0.55, 3.66, 12.2, 1.15,
        [
            "데이터는 직접 촬영했으며, 클래스마다 서로 다른 영상 6개를 사용했습니다.",
            "MediaPipe로 33개 관절의 x, y, z를 뽑고, 30프레임 구간을 stride 15로 만들었습니다. 입력 모양은 (30, 99)입니다.",
            "학습과 검증은 영상 단위로 나누었습니다. 검증 영상은 leg_04, neck_03, side_06이고, 학습 237구간, 검증 39구간입니다. 테스트 3편은 학습과 검증에 넣지 않았습니다.",
        ],
        size=15,
    )
    for index, name in enumerate(("class_leg.jpg", "class_neck.jpg", "class_side.jpg")):
        slide.shapes.add_picture(
            str(ASSET / name), Inches(0.55 + index * 4.2), Inches(5.05), width=Inches(4.0)
        )

    # Page 4. Model and experiments.
    slide = prs.slides[3]
    add_heading(slide, 0.50, 1.40, 7.6, "기본 내용")
    add_sentences(
        slide, 0.50, 1.82, 7.5, 2.5,
        [
            "최종 모델은 제공된 ActionMLP입니다.",
            "(30, 99)를 펼친 2970차원에서 128, 64를 거쳐 3클래스로 출력합니다.",
            "손실은 CrossEntropy이고, Adam 학습률 0.001, 배치 16, 30에폭으로 학습했습니다.",
            "베이스라인의 출력은 2클래스였으므로, 출력층만 3으로 바꾸었습니다.",
        ],
        size=15,
    )
    add_heading(slide, 0.50, 4.40, 7.6, "실험 스토리")
    add_sentences(
        slide, 0.50, 4.82, 7.5, 2.2,
        [
            "실험 1은 출력층만 3으로 바꿨고, 검증 39구간은 100%였습니다.",
            "실험 2는 가중치를 유지한 채 가로 테스트를 평가했습니다. 다리는 86% 정답이고, 목 79%와 옆구리 73%는 다리입니다.",
            "실험 3은 베이스라인과 비교하려고 같은 MLP에 프레임 속도를 붙였습니다.",
            "속도 모델도 검증은 100%였고, 테스트 3편은 여전히 다리 운동으로 예측했습니다.",
            "속도를 더해도 좋아지지 않아, 최종 모델은 출력만 3인 베이스라인입니다.",
        ],
        size=15,
    )
    slide.shapes.add_picture(str(ASSET / "mlp_arch.png"), Inches(8.15), Inches(1.55), height=Inches(5.4))

    # Page 5. Analysis. Keep the template code box at the lower right.
    slide = prs.slides[4]
    add_heading(slide, 0.50, 1.40, 6.2, "혼동 행렬")
    add_sentences(
        slide, 0.50, 1.82, 6.2, 1.5,
        [
            "오른쪽 행렬의 행은 정답이고, 열은 예측입니다.",
            "목 운동과 옆구리 운동의 대부분이 다리 운동으로 들어갔습니다.",
        ],
        size=15,
    )
    add_heading(slide, 0.50, 3.40, 6.2, "실패 분석")
    add_sentences(
        slide, 0.50, 3.82, 6.2, 3.2,
        [
            "14주차 안내대로 틀린 클립의 관절을 다시 그렸습니다.",
            "목 운동은 고개가 기울어 있고, 옆구리 운동은 팔이 벌어져 있습니다.",
            "그 자세가 보이는데도 예측은 다리 운동으로 남습니다.",
            "데이터 쪽 원인은 학습이 세로 근거리이고 테스트가 가로 전신인 점입니다.",
            "모델 쪽 원인은 시간 순서를 한 벡터로 펴서 보지 않는 점입니다.",
            "시간이 더 있다면 같은 화각의 영상을 학습에 넣겠습니다.",
        ],
        size=15,
    )
    slide.shapes.add_picture(str(ASSET / "cm_test.png"), Inches(8.45), Inches(1.45), width=Inches(4.35))

    # Page 6. Reproducibility.
    slide = prs.slides[5]
    add_heading(slide, 0.50, 1.40, 7.6, "실행 방법")
    add_sentences(
        slide, 0.50, 1.82, 7.5, 3.3,
        [
            "Python 버전은 3.10입니다.",
            "설치 명령은 conda env create -f AI_ML_Python/environment.yml 입니다.",
            "학습 명령은 python AI_ML_Python/scripts/p3_train_mlp.py 입니다.",
            "데모는 테스트 영상 위에 예측을 표시하고, 이어서 같은 관절을 골격으로 보여 줍니다.",
            "실행은 python AI_ML_Python/scripts/build_demo_video.py 이고, 결과는 templates/demo.mp4 입니다.",
        ],
        size=15,
    )
    add_heading(slide, 0.50, 5.20, 7.6, "결과 요약")
    add_sentences(
        slide, 0.50, 5.60, 12.2, 1.4,
        [
            "같은 관절 좌표는 AI_ML_Python/data/output 의 Unity CSV로 저장됩니다.",
            "원본 영상은 올리지 않으므로, 키포인트가 있으면 p2 다음에 p3를 실행합니다.",
            "검증 39구간은 모두 맞았고, 테스트 3편 중 다리 운동만 정답입니다.",
        ],
        size=15,
    )
    slide.shapes.add_picture(str(ASSET / "shot_side_stretch.jpg"), Inches(8.20), Inches(1.55), width=Inches(4.5))

    prs.save(TEMPLATE)
    prs.save(OUTPUT)
    print(f"slides={len(prs.slides)} saved template and report")


if __name__ == "__main__":
    build()
