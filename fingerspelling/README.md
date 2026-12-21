# 정적 지화 인식 (ASL A–Z)

R&E 1단계로, 손 모양 하나로 알파벳을 표현하는 정적 지화를 실시간으로 분류했습니다. 처음에는 이미지 CNN으로 시도했고, 최종적으로는 MediaPipe 손 랜드마크 + **1-NN(k=1 kNN)** 으로 정리했습니다.

## 최종본: kNN

| 파일 | 역할 |
| --- | --- |
| `knn_collect_webcam.py` | 웹캠으로 라벨별 제스처를 녹화해 랜드마크를 `LEARNED/<라벨>.json`에 저장 |
| `knn_collect_video.py` | 같은 작업을 미리 찍은 영상 파일로 수행 |
| `knn_recognize.py` | 저장된 랜드마크와 거리를 비교해 가장 가까운 라벨로 실시간 분류 (1-NN) |
| `knn_recognize_scaled.py` | 이마 폭을 기준 길이로 써서 촬영 거리 차이를 보정한 버전 |
| `LEARNED/` | 라벨별 학습 랜드마크 (A–Z, Space, Del) |

```bash
cd fingerspelling
python knn_recognize.py
```

## 초기 실험

kNN에 앞서 시도한 방법들입니다.

| 파일 | 내용 |
| --- | --- |
| `cnn_keras_train.py` → `gesture_classifier.h5` | 64×64 이미지 CNN (Keras) |
| `cnn_keras_recognize.py`, `cnn_keras_verify_image.py` | 위 모델로 웹캠 / 단일 이미지 판별 |
| `cnn_keras300_train.py` → `model.keras` | 300×300 이미지 CNN (Keras) |
| `cnn_keras300_recognize.py` | 위 모델 + MediaPipe 손 영역으로 판별 |
| `cnn_torch_train.py` → `skeleton_model.pt` | 같은 실험의 PyTorch 버전 |
| `lstm_prototype.py` | 연속 동작 인식(BiLSTM, `../code/`)으로 넘어가기 전 LSTM 시험 |
| `util_read_h5.py` | `.h5` 모델 구조 확인용 |
