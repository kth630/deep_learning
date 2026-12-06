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


from .optimizers import SGD  # optimizer.py는 팀에서 만든 실제 파일명에 맞춰줘

# 학습 시작 전에 한 번만 생성
model = SimpleConvNet(output_size=17)  # 실제 클래스가 17개일 때
optimizer = SGD(lr=0.01)

# 학습 데이터에서 첫 배치 32장 꺼내기
x_batch, t_batch = x_train[:32], t_train[:32]

# 한 배치 학습
before = model.params["W1"].copy()
grads = model.gradient(x_batch, t_batch)
optimizer.update(model.params, grads)

print("합성곱 가중치가 바뀌었나?", (before != model.params["W1"]).any())
