# SLingo — 수어 인식 (Python)

웹캠 영상에서 손·어깨 랜드마크를 뽑아 **양방향 LSTM(BiLSTM)으로 한국 수어 단어를 인식**하고, 인식된 단어들을 **로컬 LLM으로 자연스러운 문장**으로 바꾸는 코드입니다. 같은 모델을 Android 앱 [slingo-android](https://github.com/kmshyun/slingo-android)에서 온디바이스로 돌립니다.

- 2025 광주과학고 R&E 「딥러닝 기반 수어 인식 및 자연어 변환을 위한 실시간 통합 시스템 개발」
- 2026 광주광역시 과학전람회 산업과 에너지 부문 우수상(전국대표작), 제72회 전국과학전람회 장려상

## 결과

| 항목 | 값 |
| --- | --- |
| BiLSTM 테스트 정확도 (웹캠 데이터) | 0.980 (loss 0.0625) |
| 앱(스마트폰 전면 카메라) 인식 정확도 | 87% |
| 인식 단어 수 | 32개 (앱 기준) |
| 정적 지화(ASL A–Z) | 1-NN, 실시간 분류 |

## 시스템 구조

```
카메라 프레임
  → MediaPipe Hand/Pose Landmarker (Tasks API)
  → 139차원 특징 (양손 21×3 좌표, 손 마스크, 어깨 중점·어깨폭 기준 상대좌표)
  → BiLSTM (2층, hidden 192) → 단어
  → Ollama(mistral) 문장 다듬기 + 검증 가드 → 문장
```

## 내가 맡은 부분

팀 프로젝트(3인)이며, 저는 다음을 맡았습니다.

- **데이터 수집**: `code/collect.py` — 앱과 같은 `.task` 모델·같은 전처리로 수집해 학습/추론 불일치를 없앰
- **정적 지화 인식(kNN)**: `fingerspelling/`
- **LLM 연결**: `code/final.py`의 `make_sentence()` — 원래 단어의 60% 이상이 문장에 남지 않거나 문장이 지나치게 길어지면 LLM 출력을 버리고 단어열을 그대로 쓰는 가드
- **Android 앱**: [slingo-android](https://github.com/kmshyun/slingo-android)

BiLSTM 모델 설계와 학습은 주로 팀원이 맡았습니다.

## 문제와 해결

1. **웹캠에선 되는데 앱에선 안 됨** — 학습 데이터는 MediaPipe 레거시 API, 앱은 Tasks API로 추출해 손 z좌표·handedness 분포가 달랐습니다. 수집기를 앱과 같은 모델·전처리로 다시 만들고(`collect.py`), 특징이 앱과 같은지 `verify_parity.py`로 확인했습니다.
2. **과적합** — 같은 날 한 세션에서 찍은 클립이라 클래스 내 데이터가 거의 복사본이었습니다. 실제 사용에서 생기는 변형만 골라 7가지로 증강했습니다. 동작 속도(0.7~1.4배), 프레임 누락, 앞뒤 잘림, 한 손 검출 실패, 손 회전·크기, 랜드마크 지터, 카메라 거리·위치입니다(`augment.py`, `3learn_aug.py`).
3. **LLM이 없는 내용을 지어냄** — 위의 검증 가드로 막았습니다.

## 폴더

| 경로 | 설명 |
| --- | --- |
| `code/collect.py` | 데이터 수집기 |
| `code/2learn.py`, `code/3learn_aug.py`, `code/augment.py` | 학습 / 증강 학습 |
| `code/final.py` | 실시간 인식 + 문장 변환 실행 |
| `code/export_sign_model.py` | PyTorch 가중치 → 앱용 `sign_lstm.bin` + `sign_model.json` |
| `code/verify_parity.py` | 특징 추출이 앱과 같은지 검증 |
| `code/checkpoints/` | 학습된 BiLSTM (`best_lstm.pt`가 앱에 들어간 32단어 모델) |
| `code/dataset/` | 단어별 랜드마크 클립 (`.npy`) |
| `fingerspelling/` | 정적 지화(ASL A–Z) 인식: kNN 최종본과 CNN·LSTM 초기 실험 ([설명](fingerspelling/README.md)) |
| `slingo_avatar/` | 랜드마크 → VRM 아바타 수어 시범 |

## 실행

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
ollama pull mistral          # 문장 변환을 쓸 때
python code/final.py         # k: 문장 확정, q: 종료

# 학습한 모델을 앱으로 내보내기 (slingo-android를 같은 폴더에 클론했을 때)
python code/export_sign_model.py   # 다른 위치면 SLINGO_ASSETS=/path/to/assets
```

학습된 모델(`.pt`, `.h5`, `.keras`)과 아바타 에셋은 Git LFS로 관리합니다.

## 개발 방식

설계·데이터 수집·실험·평가는 직접 했고, 일부 코드 구현과 디버깅에 생성형 AI 도구의 도움을 받았습니다.
