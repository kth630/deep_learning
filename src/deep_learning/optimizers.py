import numpy as np

class SGD:
    def __init__(self, lr=0.01):
        self.lr = lr

    def update(self, params, grads):
        """파라미터를 학습률과 기울기로 제자리 갱신한다."""
        for name in params:
            params[name][...] -= self.lr * grads[name]
            
class Momentum:
    def __init__(self, lr=0.01, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.v = {}

    def update(self, params, grads):
        for key, param in params.items():
            if key not in self.v:
                self.v[key] = np.zeros_like(param)

            # 이전 이동량의 일부를 이번 기울기와 함께 반영
            self.v[key] = self.momentum * self.v[key] - self.lr * grads[key]
            param += self.v[key]


class AdaGrad:
    def __init__(self, lr=0.01, eps=1e-7):
        self.lr = lr
        self.eps = eps
        self.h = {}

    def update(self, params, grads):
        for key, param in params.items():
            grad = grads[key]

            if key not in self.h:
                self.h[key] = np.zeros_like(param)

            self.h[key] += grad ** 2
            param -= self.lr * grad / (np.sqrt(self.h[key]) + self.eps)
