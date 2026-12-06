import numpy as np


def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(x)
    y = exp_x / np.sum(exp_x, axis=1, keepdims=True)
    return y


def cross_entropy_loss(x, t):
    """softmax 적용 전 점수 (N, C)와 정수 또는 원핫 정답으로 평균 손실을 계산한다."""
    if t.ndim != 1:
        t = np.argmax(t, axis=1)

    # log(softmax)를 직접 계산해 확률이 0으로 반올림되는 문제를 피한다.
    shifted = x - np.max(x, axis=1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    return -np.mean(log_probs[np.arange(len(t)), t])


class SoftmaxWithLoss:
    def __init__(self):
        self.y = None
        self.t = None
        self.loss = None

    def forward(self, x, t):
        """클래스 점수와 정수 또는 원핫 정답으로 평균 교차 엔트로피를 계산한다."""
        if t.ndim != 1:
            t = np.argmax(t, axis=1)
        self.y = softmax(x)
        self.t = t

        self.loss = cross_entropy_loss(x, t)
        return self.loss

    def backward(self, dout=1):
        """클래스 점수에 대한 평균 교차 엔트로피의 기울기를 반환한다."""
        batch_size = self.y.shape[0]
        dx = self.y.copy()
        dx[np.arange(batch_size), self.t] -= 1
        return dx * (dout / batch_size)
