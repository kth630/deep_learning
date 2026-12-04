import numpy as np

def im2col(x, FH, FW, stride=1, pad=0):
    """
    CNN 합성곱 연산을 위해 입력 데이터의 윈도우를 2차원 행렬로 변환한다.

    Parameters
    ----------
    x : np.ndarray
        입력 데이터. Shape: (N, C, H, W)
    FH : int
        필터 높이.
    FW : int
        필터 너비.
    stride : int, optional
        윈도우 이동 간격. 기본값 1.
    pad : int, optional
        입력 데이터의 상하좌우 제로 패딩 크기. 기본값 0.

    Returns
    -------
    col : np.ndarray
        각 윈도우를 행 단위로 펼친 2차원 배열.
        Shape: (N * OH * OW, C * FH * FW)
        OH = (H + 2 * pad - FH) // stride + 1
        OW = (W + 2 * pad - FW) // stride + 1
    """
    
    N, C, H, W = x.shape

    # 출력 특징맵의 크기 계산
    out_h = int(1+(H + 2 * pad - FH) // stride)
    out_w = int(1+(W + 2 * pad - FW) // stride)

    # padding 적용
    img = np.pad(x, [(0, 0), (0, 0), (pad, pad), (pad, pad)], 'constant')

    # 윈도우를 저장할 빈 배열 생성
    col = np.zeros((N, C, FH, FW, out_h, out_w))

    for y in range(FH):
        y_max = y + stride*out_h
        for fx in range(FW):
            x_max = fx + stride*out_w
            col[:, :, y, fx, :, :] = img[:, :, y:y_max:stride, fx:x_max:stride]

    col = col.transpose(0, 4, 5, 1, 2, 3).reshape(N*out_h*out_w, C*FH*FW)
    return col



class Convolution:
    def __init__(self, W, b, stride=1, pad=0):
        self.W = W
        self.b = b
        self.stride = stride
        self.pad = pad

    def forward(self, x):
        FN, C, FH, FW = self.W.shape
        N, C, H, W = x.shape
        out_h = int(1 + (H + 2*self.pad - FH) / self.stride)
        out_w = int(1 + (W + 2*self.pad - FW) / self.stride)
     
        self.x = x
        self.col = im2col(x, FH, FW, self.stride, self.pad)
        self.col_W = self.W.reshape(FN, -1).T # 필터 하나가 하나의 열에 해당 하도록 변환
        out = np.dot(self.col, self.col_W) + self.b # 합성곱 계산
        return out.reshape(N, out_h, out_w, -1).transpose(0, 3, 1, 2)


class Relu:
    def __init__(self):
        self.mask = None

    def forward(self, x):
        self.mask = (x <= 0)
        out = x.copy()
        out[self.mask] = 0
        return out


class Pooling:
    def __init__(self, pool_h, pool_w, stride=2, pad=0):
        self.pool_h = pool_h
        self.pool_w = pool_w
        self.stride = stride
        self.pad = pad

    def forward(self, x):
        N, C, H, W = x.shape
        out_h = (H + 2 * self.pad - self.pool_h) // self.stride + 1
        out_w = (W + 2 * self.pad - self.pool_w) // self.stride + 1

        if self.pad:
            # 패딩이 음수 입력보다 큰 최댓값으로 선택되지 않도록 한다.
            x = np.pad(x.astype(float, copy=False),
                       ((0, 0), (0, 0), (self.pad, self.pad), (self.pad, self.pad)),
                       mode='constant', constant_values=-np.inf)

        col = im2col(x, self.pool_h, self.pool_w, self.stride, 0)
        col = col.reshape(-1, self.pool_h * self.pool_w)

        out = np.max(col, axis=1)

        return out.reshape(N, out_h, out_w, C).transpose(0, 3, 1, 2)


class Affine:
    def __init__(self, W, b):
        self.W = W
        self.b = b

    def forward(self, x):
        self.original_x_shape = x.shape
        N = x.shape[0]
        self.x = x.reshape(N, -1)
        return np.dot(self.x, self.W) + self.b

def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(x)
    y = exp_x / np.sum(exp_x, axis=1, keepdims=True)
    return y
