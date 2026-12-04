class SGD:
    def __init__(self, lr=0.01):
        self.lr = lr

    def update(self, params, grads):
        """파라미터를 학습률과 기울기로 제자리 갱신한다."""
        for name in params:
            params[name][...] -= self.lr * grads[name]
