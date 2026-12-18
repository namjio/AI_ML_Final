"""Fill the course report template with this project's results."""

import json
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

REPO = Path(__file__).resolve().parents[2]
TEMPLATE = REPO / "templates" / "Final_Project_Report_Template.pptx"
OUTPUT = REPO / "templates" / "Final_Project_Report.pptx"
ASSET = REPO / "templates" / "assets"
METRICS = json.loads((ASSET / "metrics.json").read_text(encoding="utf-8"))

BLUE = RGBColor(0x00, 0x6C, 0xB8)
DARK = RGBColor(0x45, 0x45, 0x45)
GRAY = RGBColor(0x7A, 0x87, 0x94)
FONT = "맑은 고딕"

NAMES = {
    "leg_exercise": "다리 운동",
    "neck_exercise": "목 운동",
    "side_stretch": "옆구리 운동",
}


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


def add_text(slide, x, y, w, h, paragraphs, space=4):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame
    frame.word_wrap = True
    for index, runs in enumerate(paragraphs):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.space_after = Pt(space)
        for text, size, color, bold in runs:
            run = paragraph.add_run()
            run.text = text
            style_run(run, size, color, bold)
    return shape


def add_header(slide, title):
    # The template's blue block covers the top-left, so titles start at 1.82".
    add_text(slide, 1.82, 0.36, 7.2, 0.28, [[("Final Project · Report", 13, BLUE, False)]], space=0)
    add_text(slide, 1.82, 0.64, 10.3, 0.46, [[(title, 26, BLUE, True)]], space=0)
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(1.82), Inches(1.16), Inches(1.7), Inches(0.045)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()


def content_layout(prs):
    for layout in prs.slide_layouts:
        if layout.name == "2_사용자 지정 레이아웃":
            return layout
    raise RuntimeError("Template content layout was not found")


def fill_box(shape, text, size, color, bold=False):
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    paragraph = frame.paragraphs[0]
    run = paragraph.add_run()
    run.text = text
    style_run(run, size, color, bold)


def pct(value):
    return f"{value * 100:.0f}%"


def video_line(item):
    truth = NAMES[item["truth"]]
    pred = NAMES[item["pred"]]
    mark = "정답" if item["truth"] == item["pred"] else "오답"
    return f"{truth}  →  예측 {pred}  {pct(item['confidence'])}  {mark}"


def build():
    prs = Presentation(TEMPLATE)
    videos = METRICS["videos"]
    by_truth = {item["truth"]: item for item in videos}
    train = METRICS["train_counts"]
    val = METRICS["val_counts"]
    val_videos = METRICS["val_videos"]

    title = prs.slides[0]
    for shape in title.shapes:
        if not shape.has_text_frame:
            continue
        for paragraph in shape.text_frame.paragraphs:
            for run in paragraph.runs:
                if run.text.startswith("기술 보고서"):
                    run.text = "도수체조 동작 분류"

    analysis = prs.slides[4]
    for shape in analysis.shapes:
        if shape.name == "Code" and shape.has_text_frame:
            frame = shape.text_frame
            frame.clear()
            paragraph = frame.paragraphs[0]
            run = paragraph.add_run()
            run.text = "혼동 행렬과 오답 장면은 다음 슬라이드에 있다."
            style_run(run, 16, RGBColor(0xF4, 0xF7, 0xF8), False)

    layout = content_layout(prs)

    def new_slide(title_text, subtitle, body, detail):
        slide = prs.slides.add_slide(layout)
        fill_box(slide.placeholders[0], title_text, 28, BLUE, True)
        fill_box(slide.placeholders[10], subtitle, 16, DARK, False)
        fill_box(slide.placeholders[11], body, 15, DARK, False)
        fill_box(slide.placeholders[12], detail, 15, DARK, False)
        return slide

    slide = new_slide(
        "문제와 라벨",
        "픽셀이 아니라 33개 관절로 도수체조 세 동작을 구분한다.",
        "1번 다리 운동, 3번 목 운동, 5번 옆구리 운동. 영상 파일 하나가 한 동작이다.",
        "움직이는 부위가 다리, 목, 팔이라 관절 궤적으로 나눈다.",
    )
    new_slide(
        "데이터 획득과 구성",
        "직접 촬영했다. 클래스마다 영상 6개, 테스트 3편은 학습에 넣지 않았다.",
        "33관절, 30프레임, stride 15. 입력은 (30, 99)다.",
        f"검증 영상은 {val_videos['leg_exercise']}, {val_videos['neck_exercise']}, {val_videos['side_stretch']}. 학습 {sum(train)}창, 검증 {sum(val)}창.",
    )
    new_slide(
        "모델 기본 내용",
        "제공된 ActionMLP다. 출력만 2클래스에서 3으로 바꿨다.",
        "2970 → 128 → 64 → 3. Adam 0.001, batch 16, epoch 30.",
        f"검증 {sum(val)}창 정확도 {pct(METRICS['val_acc'])}. 검증은 클래스당 영상 1개라 일반화 점수는 아니다.",
    )
    leg = by_truth["leg_exercise"]
    neck = by_truth["neck_exercise"]
    side = by_truth["side_stretch"]
    new_slide(
        "실험 스토리",
        "검증 100%가 다른 화각에서도 되는지, 학습에 없는 테스트로 확인했다.",
        "실험 1. 출력만 3으로 바꿨다. 검증 정확도는 100%였다.",
        f"실험 2. 다리 {pct(leg['confidence'])} 정답. 목 {pct(neck['confidence'])}, 옆구리 {pct(side['confidence'])}는 다리로 오답.",
    )
    slide = new_slide(
        "테스트 결과와 혼동 행렬",
        "행은 정답, 열은 예측이다. 목과 옆구리가 다리로 들어간다.",
        f"다리 {pct(leg['confidence'])} 정답.",
        f"목 {pct(neck['confidence'])}, 옆구리 {pct(side['confidence'])}는 다리로 오답.",
    )
    slide.shapes.add_picture(str(ASSET / "cm_test.png"), Inches(6.7), Inches(3.9), width=Inches(6.0))
    new_slide(
        "실패 분석",
        "틀린 클립의 관절을 다시 그렸다. 자세는 보이는데 예측은 다리다.",
        "3번은 고개가 기울고, 5번은 팔이 벌어진다.",
        "학습은 세로 근거리, 테스트는 가로 전신이다. MLP는 시간 순서를 구조로 보지 않는다.",
    )
    slide = new_slide(
        "데모에서 보이는 것",
        "카메라 영상이 아니다. 테스트 관절 좌표를 골격으로 재생한다.",
        "왼쪽 위가 수행 동작, 왼쪽 아래가 예측이다. 빨강은 오답이다.",
        "같은 좌표를 data/output 의 Unity CSV로 저장한다.",
    )
    for index, name in enumerate(("shot_leg_exercise.jpg", "shot_neck_exercise.jpg", "shot_side_stretch.jpg")):
        slide.shapes.add_picture(str(ASSET / name), Inches(6.55 + index * 2.15), Inches(4.15), width=Inches(2.05))
    new_slide(
        "다시 실행하는 순서",
        "원본 영상은 레포에 없다. 키포인트부터 다시 실행한다.",
        "Python 3.10. conda env create -f AI_ML_Python/environment.yml",
        "p2로 데이터셋, p3로 학습, build_demo_video.py 가 골격 데모와 Unity CSV를 만든다.",
    )

    # Current order: 0 title, 1 contents, 2 dataset, 3 model, 4 analysis,
    # 5 repro, 6 thanks, then the eight new slides.
    order = [0, 1, 2, 7, 8, 3, 9, 10, 4, 11, 12, 13, 5, 14, 6]
    id_list = prs.slides._sldIdLst
    elements = list(id_list)
    for element in elements:
        id_list.remove(element)
    for index in order:
        id_list.append(elements[index])

    for number, slide in enumerate(prs.slides, 1):
        for shape in slide.shapes:
            if shape.has_text_frame and "슬라이드 번호" in shape.name:
                paragraphs = shape.text_frame.paragraphs
                if paragraphs and paragraphs[0].runs:
                    paragraphs[0].runs[0].text = str(number)

    prs.save(OUTPUT)
    prs.save(TEMPLATE)
    print(f"Saved {OUTPUT} and {TEMPLATE} slides={len(prs.slides)}")


if __name__ == "__main__":
    build()
