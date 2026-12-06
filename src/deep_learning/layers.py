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
    out_h = 1+(H + 2 * pad - FH) // stride
    out_w = 1+(W + 2 * pad - FW) // stride

    # padding 적용
    img = np.pad(x, [(0, 0), (0, 0), (pad, pad), (pad, pad)], 'constant')

    # 윈도우를 저장할 배열 생성
    col = np.zeros((N , C, FH, FW, out_h, out_w)) # 윈도우의 위치별로 저장되어 있음

    for y in range(FH):
        y_max = y + stride*out_h
        for fx in range(FW):
            x_max = fx + stride*out_w
            col[:, :, y, fx, :, :] = img[:, :, y:y_max:stride, fx:x_max:stride]

    col = col.transpose(0, 4, 5, 1, 2, 3).reshape(N*out_h*out_w, C*FH*FW) # transpose를 통해 윈도우 별로 배열에 저장되게 하고 reshape을 통해 윈도우별로 행으로 저장 
    return col


def col2im(col, x_shape, FH, FW, stride=1, pad=0):
    """펼쳐진 기울기를 입력 위치에 더해 (N, C, H, W)로 되돌린다."""
    N, C, H, W = x_shape
    out_h = (H + 2 * pad - FH) // stride + 1
    out_w = (W + 2 * pad - FW) // stride + 1

    # im2col의 행 순서를 창 위치와 필터 위치로 되돌린다.
    col = col.reshape(N, out_h, out_w, C, FH, FW).transpose(0, 3, 4, 5, 1, 2) #  reshape을 통해 배열로 복원, transpose를 통해 각 배열에 필터 위치 별로 저장
    img = np.zeros((N, C, H + 2 * pad, W + 2 * pad), dtype=col.dtype)

   
    for y in range(FH):
        y_max = y + stride * out_h
        for fx in range(FW):
            x_max = fx + stride * out_w
            img[:, :, y:y_max:stride, fx:x_max:stride] += col[:, :, y, fx, :, :]

    # 패딩 영역을 제외하고 원래 입력 크기로 반환한다.
    return img[:, :, pad:pad + H, pad:pad + W]


class Convolution:
    def __init__(self, W, b, stride=1, pad=0):
        self.W = W
        self.b = b
        self.stride = stride
        self.pad = pad
        # 순전파에서 저장해 역전파에 사용하는 값
        self.x = None
        self.col = None
        self.col_W = None
        # 학습 파라미터의 기울기
        self.dW = None
        self.db = None

    def forward(self, x):
        FN, C, FH, FW = self.W.shape
        N, C, H, W = x.shape
        out_h = 1 + (H + 2*self.pad - FH) // self.stride
        out_w = 1 + (W + 2*self.pad - FW) // self.stride
     
        self.x = x
        self.col = im2col(x, FH, FW, self.stride, self.pad)
        self.col_W = self.W.reshape(FN, -1).T # 필터 하나가 하나의 열에 해당 하도록 변환
        out = np.dot(self.col, self.col_W) + self.b # 합성곱 계산
        return out.reshape(N, out_h, out_w, -1).transpose(0, 3, 1, 2)

    def backward(self, dout):
        """출력 기울기에서 입력·필터·편향 기울기를 계산한다."""
        FN, C, FH, FW = self.W.shape
        # (N, FN, OH, OW) -> (N * OH * OW, FN)
        dout = dout.transpose(0, 2, 3, 1).reshape(-1, FN)

        # 편향은 모든 출력 위치에서 공유되고, 필터는 각 입력 창에 적용된다.
        self.db = np.sum(dout, axis=0)
        self.dW = np.dot(self.col.T, dout).T.reshape(self.W.shape)

        # 펼쳐진 입력 기울기를 구한 뒤 겹치는 위치를 col2im에서 합친다.
        dcol = np.dot(dout, self.col_W.T)
        return col2im(dcol, self.x.shape, FH, FW, self.stride, self.pad)


class Relu:
    def __init__(self):
        self.mask = None

    def forward(self, x):
        self.mask = (x <= 0)
        out = x.copy()
        out[self.mask] = 0
        return out

    def backward(self, dout):
        """순전파에서 0 이하였던 위치의 기울기를 0으로 만든다."""
        dx = dout.copy()
        dx[self.mask] = 0
        return dx


class Pooling:
    def __init__(self, pool_h, pool_w, stride=2, pad=0):
        self.pool_h = pool_h
        self.pool_w = pool_w
        self.stride = stride
        self.pad = pad
        self.x_shape = None
        self.arg_max = None

    def forward(self, x):
        self.x_shape = x.shape
        N, C, H, W = x.shape
        # 출력 크기 계산
        out_h = (H + 2 * self.pad - self.pool_h) // self.stride + 1
        out_w = (W + 2 * self.pad - self.pool_w) // self.stride + 1

        # 패딩 처리
        if self.pad:
            # 패딩이 음수 입력보다 큰 최댓값으로 선택되지 않도록 한다.
            x = np.pad(x.astype(float, copy=False),
                       ((0, 0), (0, 0), (self.pad, self.pad), (self.pad, self.pad)),
                       mode='constant', constant_values=-np.inf)

        col = im2col(x, self.pool_h, self.pool_w, self.stride, 0)
        col = col.reshape(-1, self.pool_h * self.pool_w)  # 한 행에 한 채널의 윈도우만 존재하도록 reshpae

        self.arg_max = np.argmax(col, axis=1)   # 행별로 최댓값의 인덱스 저장, 역전파에서 어느 위치로 기울기를 전달해야할지 알기 위해 저장
        out = np.max(col, axis=1)

        return out.reshape(N, out_h, out_w, C).transpose(0, 3, 1, 2)

    def backward(self, dout):
        """각 풀링 창에서 최댓값이 있던 위치에만 기울기를 전달한다."""
        N, C, out_h, out_w = dout.shape
        dout = dout.transpose(0, 2, 3, 1).reshape(-1)

        dmax = np.zeros((dout.size, self.pool_h * self.pool_w), dtype=dout.dtype) # 기울기를 저장할 배열 생성
        dmax[np.arange(dout.size), self.arg_max] = dout # 순전파에서 저장한 최댓값 인덱스에 기울기 저장
    

        dcol = dmax.reshape(N * out_h * out_w, C * self.pool_h * self.pool_w) # im2col형태로 복원
        return col2im(dcol, self.x_shape, self.pool_h, self.pool_w,
                      self.stride, self.pad)


class Affine:
    def __init__(self, W, b):
        self.W = W
        self.b = b
        self.original_x_shape = None  # 역전파에서 입력의 원래 형태를 복원하기 위해 저장
        self.x = None
        self.dW = None
        self.db = None

    def forward(self, x):
        self.original_x_shape = x.shape
        N = x.shape[0]
        self.x = x.reshape(N, -1)   # 특징맵이 입력되는 경우 배치축을 유지한채 Flatten을 수행, 이미 2차원 형태인 경우는 기존 형태 유지
        return np.dot(self.x, self.W) + self.b

    def backward(self, dout):
        """가중치·편향 기울기를 저장하고 입력 기울기를 원래 모양으로 돌린다."""
        self.dW = np.dot(self.x.T, dout)
        self.db = np.sum(dout, axis=0)
        dx = np.dot(dout, self.W.T)
        return dx.reshape(self.original_x_shape) # flatten 이전의 입력 형태로 기울기 복원
