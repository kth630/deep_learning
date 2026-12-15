
# CNN에서 최적화 알고리즘에 따른 학습 성능 비교 분석

NumPy를 활용하여 CNN과 최적화 알고리즘을 직접 구현하고, 손그림 이모지 분류 환경에서 SGD, Momentum, AdaGrad의 학습 성능을 비교한 프로젝트입니다.

## 1. Directory Structure

```text
deep_learning/
├── src/deep_learning/          # CNN 구현 및 학습 코드
├── result/                    # 실험 결과 및 시각화 자료
│   └── 20261210_201031/
│       ├── comparison/        # 옵티마이저 간 비교 결과
│       └── figures/
│           ├── within/        # 옵티마이저 내 비교 그래프
│           └── comparison/    # 옵티마이저 간 비교 그래프
├── scripts/                   # 실험 결과 시각화 코드
├── viz/                       # 역전파 동작 원리 시각화
├── pyproject.toml             # 프로젝트 환경 및 의존성 설정
├── uv.lock                    # 의존성 버전 관리
└── README.md
```

## 2. Source Code

| 파일 | 주요 기능 |
|---|---|
| `data.py` | 데이터셋 다운로드, 전처리, 데이터 분할 및 미니배치 생성 |
| `layers.py` | im2col, col2im 및 각 계층의 순전파·역전파 구현 |
| `losses.py` | Softmax 및 Cross Entropy Error 구현 |
| `model.py` | CNN 모델 구성, 가중치 초기화, 예측 및 기울기 계산 |
| `optimizers.py` | SGD, Momentum, AdaGrad 구현 |
| `train.py` | 모델 학습 및 검증·테스트 평가 |

## 3. Experiment Results

| 파일 및 디렉터리 | 내용 |
|---|---|
| `config.json` | 실험 환경 및 하이퍼파라미터 설정 |
| `SGD.csv` | SGD 학습률별 실험 결과 |
| `Momentum.csv` | Momentum 학습률별 실험 결과 |
| `AdaGrad.csv` | AdaGrad 학습률별 실험 결과 |
| `comparison/` | 선택된 학습률을 적용한 옵티마이저별 실험 결과 |
| `comparison/summary.csv` | 최종 성능 비교 및 수렴 속도 요약 |
| `comparison/*_confusion.csv` | 옵티마이저별 혼동행렬 |
| `figures/within/` | 학습률별 성능 비교 그래프 |
| `figures/comparison/` | 옵티마이저 간 성능 비교 그래프 및 혼동행렬 |

## 4. Visualization

| 파일 | 내용 |
|---|---|
| `scripts/plot_experiment_results.py` | 실험 결과 CSV 기반 그래프 생성 |
| `viz/col2im_verified.html` | col2im 연산 과정 시각화 |
| `viz/conv_backward.html` | Convolution 역전파 시각화 |
| `viz/pooling_backward.html` | Max Pooling 역전파 시각화 |

