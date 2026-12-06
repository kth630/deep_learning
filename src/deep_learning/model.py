from collections import OrderedDict

import numpy as np

from .layers import Affine, Convolution, Pooling, Relu
from .losses import SoftmaxWithLoss


class SimpleConvNet:
    """단순한 합성곱 신경망: conv - relu - pool - affine - relu - affine.

    predict는 클래스 점수, loss는 softmax와 교차 엔트로피 손실을 계산한다.
    """

    def __init__(self, input_dim=(1, 32, 32), conv_param=None,
                 hidden_size=100, output_size=18, weight_init_std=0.01):
        if conv_param is None:
            conv_param = {'filter_num': 8, 'filter_size': 3, 'pad': 0, 'stride': 1}

        filter_num = conv_param['filter_num']
        filter_size = conv_param['filter_size']
        filter_pad = conv_param['pad']
        filter_stride = conv_param['stride']

        # 실제 합성곱·풀링 출력 크기에 맞춰 Affine 입력 크기를 계산한다.
        conv_output_h = (input_dim[1] - filter_size + 2 * filter_pad) // filter_stride + 1
        conv_output_w = (input_dim[2] - filter_size + 2 * filter_pad) // filter_stride + 1
        if conv_output_h < 2 or conv_output_w < 2:
            raise ValueError("합성곱 출력은 2×2 풀링을 적용할 수 있는 크기여야 합니다.")
        pool_output_size = filter_num * (conv_output_h // 2) * (conv_output_w // 2)

        # 가중치 초기화 
        self.params = {}
        self.params['W1'] = weight_init_std * np.random.rand(filter_num, input_dim[0], filter_size, filter_size)
                     # np.sqrt(2.0 / (input_dim[0] * filter_size**2)) * np.random.randn(filter_num, input_dim[0], filter_size, filter_size)
        self.params['b1'] = np.zeros(filter_num)
        self.params['W2'] = weight_init_std * np.random.rand(pool_output_size, hidden_size)
                     # np.sqrt(2.0 / pool_output_size) * np.random.randn(pool_output_size, hidden_size)
        self.params['b2'] = np.zeros(hidden_size)
        self.params['W3'] = weight_init_std * np.random.randn(hidden_size, output_size)
        self.params['b3'] = np.zeros(output_size)

        # 계층 생성
        self.layers = OrderedDict()
        self.layers['Conv1'] = Convolution(self.params['W1'], self.params['b1'],
                                           conv_param['stride'], conv_param['pad'])
        self.layers['Relu1'] = Relu()
        self.layers['Pool1'] = Pooling(pool_h=2, pool_w=2, stride=2)
        self.layers['Affine1'] = Affine(self.params['W2'], self.params['b2'])
        self.layers['Relu2'] = Relu()
        self.layers['Affine2'] = Affine(self.params['W3'], self.params['b3'])

        self.last_layer = SoftmaxWithLoss()

    def predict(self, x):
        """순전파로 softmax 적용 전 클래스 점수 (N, output_size)를 반환한다."""
        for layer in self.layers.values():
            x = layer.forward(x)
        return x

    def loss(self, x, t):
        """입력 데이터 x와 정답 레이블 t로 평균 손실을 계산한다."""
        y = self.predict(x)
        return self.last_layer.forward(y, t)

    def accuracy(self, x, t, batch_size=100):
        """배치 단위로 순전파해 정확도를 계산한다."""
        if len(x) == 0 or len(x) != len(t) or batch_size <= 0:
            raise ValueError("입력과 정답은 길이가 같고 비어 있지 않아야 하며 배치 크기는 양수여야 합니다.")
        if t.ndim != 1:
            t = np.argmax(t, axis=1)

        acc = 0.0
        for i in range(0, x.shape[0], batch_size):
            tx = x[i:i + batch_size]
            tt = t[i:i + batch_size]
            y = self.predict(tx)
            y = np.argmax(y, axis=1)
            acc += np.sum(y == tt)

        return acc / x.shape[0]
    
    def gradient(self, x, t):
        """한 배치의 손실을 계산하고 각 파라미터의 기울기를 반환한다."""
        self.loss(x, t)

        # SoftmaxWithLoss에서 역전파 시작
        dout = self.last_layer.backward(1)

        # 순전파 때 지나간 층들을 거꾸로 통과
        for layer in reversed(list(self.layers.values())):
            dout = layer.backward(dout)

        return {
            'W1': self.layers['Conv1'].dW,
            'b1': self.layers['Conv1'].db,
            'W2': self.layers['Affine1'].dW,
            'b2': self.layers['Affine1'].db,
            'W3': self.layers['Affine2'].dW,
            'b3': self.layers['Affine2'].db,
        }
