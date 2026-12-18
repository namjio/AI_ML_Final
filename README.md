# 도수체조 동작 인식

MediaPipe 3D 관절 좌표로 세 가지 도수체조 동작을 구분합니다. 분류 모델은 파이썬의 ActionMLP이고, 유니티는 같은 관절 좌표를 골격으로 보여주는 쪽입니다.

## 환경

- Python 3.10
- 설치: `pip install -r requirements.txt`
- conda를 쓰면 `conda env create -f AI_ML_Python/environment.yml` 후 `conda activate ai_ml_final`

## 클래스

| 번호 | 폴더 | 이름 |
| --- | --- | --- |
| 0 | `leg_exercise` | 다리 운동 |
| 1 | `neck_exercise` | 목 운동 |
| 2 | `side_stretch` | 옆구리 운동 |

클래스마다 학습용 영상 6개입니다. 영상 단위로 나눠 5개는 학습, 1개는 검증입니다. 검증 영상은 `leg_04`, `neck_03`, `side_06`입니다. 테스트 3편은 학습과 검증에 넣지 않았습니다.

관절은 33개이고 한 프레임은 x, y, z로 99차원입니다. 길이는 30프레임, 이동은 15프레임입니다. 학습 구간은 237개, 검증 구간은 39개입니다.

원본 영상은 이 저장소에 없습니다. 키포인트는 `AI_ML_Python/data/raw_keypoints`에 있습니다.

## 모델

제공된 ActionMLP입니다. 30프레임을 펼쳐 2970차원으로 넣고, 128, 64 은닉층을 거쳐 3개 클래스로 출력합니다. 손실은 CrossEntropy, 최적화는 Adam, 학습률 0.001, 배치 16, 30에폭입니다. 베이스라인 출력은 2클래스였고, 출력층만 3으로 바꿨습니다.

학습된 가중치는 `AI_ML_Python/checkpoints/best_mlp.pth`입니다.

## 결과

검증 39구간은 모두 맞았습니다.

처음 보는 테스트 영상의 예측은 아래와 같습니다.

- 다리 운동: 예측 다리 운동 86%
- 목 운동: 예측 다리 운동 79%
- 옆구리 운동: 예측 다리 운동 73%

테스트에서는 다리 운동만 맞았습니다. 목 운동과 옆구리 운동은 다리 운동으로 예측되었습니다.

## 실행

키포인트가 있을 때 다시 실행하는 순서는 다음과 같습니다.

```bash
python AI_ML_Python/scripts/p1_2_post_processing.py
python AI_ML_Python/scripts/p2_create_dataset.py
python AI_ML_Python/scripts/p3_train_mlp.py
python AI_ML_Python/scripts/p4_predict.py
```

학습만 다시 할 때는 `python AI_ML_Python/scripts/p3_train_mlp.py`를 실행합니다.

데모는 `python AI_ML_Python/scripts/p4_predict.py`입니다. 기본 입력은 `AI_ML_Python/data/raw_keypoints/test/test_01.npz`이고, 예측 후 viser로 골격을 재생합니다. 다른 파일을 보려면 `p4_predict.py`의 `INPUT_PATH`를 바꿉니다.
