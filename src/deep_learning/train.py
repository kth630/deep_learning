import numpy as np

from deep_learning.data import load_dataset
from deep_learning.model import SimpleConvNet


def main():
    x, y = load_dataset()
    x, y = x[:5], y[:5]

    np.random.seed(42)
    model = SimpleConvNet()
    scores = model.predict(x)
    loss = model.last_layer.forward(scores, y)
    predictions = scores.argmax(axis=1)

    print(f"입력 {x.shape} → 클래스 점수 {scores.shape}")
    for i, (label, prediction) in enumerate(zip(y, predictions), start=1):
        print(f"사진 {i} | 정답 {label} | 예측 {prediction}")
    print(f"평균 손실 {loss:.4f}")


if __name__ == "__main__":
    main()
