from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
from PIL import Image


def download_dataset(save_dir="data/raw"):
    """데이터셋 ZIP을 다운로드하고 압축을 푼 뒤 이미지 폴더 경로를 반환한다."""
    url = "https://github.com/FlafyDev/emoji-drawings/archive/refs/heads/main.zip"
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory() as temp_dir:
        zip_path = Path(temp_dir) / "emoji-drawings.zip"
        urlretrieve(url, zip_path)
        with ZipFile(zip_path) as archive:
            archive.extractall(save_dir)

    return save_dir / "emoji-drawings-main" / "images"


def load_dataset(image_dir="data/raw/emoji-drawings-main/images", image_size=32):
    """로컬 PNG가 없으면 기본 위치에 다운로드한 뒤 이미지와 라벨을 반환한다."""
    paths = sorted(Path(image_dir).glob("*.png"))
    if not paths:
        # 지정한 폴더에 데이터가 없으면 기본 위치의 데이터셋을 사용한다.
        image_dir = Path("data/raw/emoji-drawings-main/images")
        if not any(image_dir.glob("*.png")):
            image_dir = download_dataset()
        paths = sorted(image_dir.glob("*.png"))

    if not paths:
        raise FileNotFoundError(f"PNG 이미지가 없습니다: {image_dir}")

    images = []
    labels = []

    for path in paths:
        with Image.open(path) as image:
            # 투명한 부분을 흰색으로 채운 뒤 흑백으로 변환한다.
            image = image.convert("RGBA")
            background = Image.new("RGBA", image.size, "white")
            image = Image.alpha_composite(background, image).convert("L")

            # 비율을 유지해 축소하고 남는 공간은 흰색으로 채운다.
            image.thumbnail((image_size, image_size), Image.Resampling.LANCZOS)
            canvas = Image.new("L", (image_size, image_size), 255)
            position = ((image_size - image.width) // 2,
                        (image_size - image.height) // 2)
            canvas.paste(image, position)
            images.append(np.asarray(canvas, dtype=np.float32) / 255.0)

        # 파일명 맨 앞의 숫자가 정답이다. '-'와 '_' 구분자를 지원한다.
        labels.append(int(re.split(r"[-_]", path.stem, maxsplit=1)[0]))

    x = np.stack(images)[:, np.newaxis, :, :]
    y = np.asarray(labels, dtype=np.int64)
    return x, y


def split_dataset(x, y, seed=42, indices_path=None):
    """클래스별로 약 80/10/10 분할해 (x, y) 쌍 세 개를 반환한다.

    같은 데이터 순서와 시드를 사용하면 같은 결과를 얻는다.
    indices_path를 지정하면 분할 인덱스를 NPZ 파일로 저장한다.
    """
    if y.ndim != 1 or len(x) != len(y) or len(y) == 0:
        raise ValueError("x와 1차원 y의 길이는 같아야 하며 비어 있으면 안 됩니다.")

    rng = np.random.default_rng(seed)
    train_indices, valid_indices, test_indices = [], [], []

    for label in np.unique(y):
        indices = np.flatnonzero(y == label)
        rng.shuffle(indices)

        # 클래스마다 섞은 뒤 80%, 90% 지점에서 나눈다.
        train_end = int(len(indices) * 0.8)
        valid_end = int(len(indices) * 0.9)
        train_indices.extend(indices[:train_end])
        valid_indices.extend(indices[train_end:valid_end])
        test_indices.extend(indices[valid_end:])

    # 각 분할 안에서도 클래스가 한쪽에 몰리지 않도록 순서를 섞는다.
    train_indices = rng.permutation(np.asarray(train_indices, dtype=np.int64))
    valid_indices = rng.permutation(np.asarray(valid_indices, dtype=np.int64))
    test_indices = rng.permutation(np.asarray(test_indices, dtype=np.int64))

    if indices_path is not None:
        indices_path = Path(indices_path)
        indices_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(indices_path, train=train_indices, valid=valid_indices, test=test_indices)

    train = (x[train_indices], y[train_indices])
    valid = (x[valid_indices], y[valid_indices])
    test = (x[test_indices], y[test_indices])
    return train, valid, test


def standardize_pixels(x_train, x_valid, x_test):
    """학습셋의 픽셀 평균과 표준편차를 세 분할에 공통으로 적용한다."""
    mean = x_train.mean()
    std = x_train.std()
    if std == 0:
        std = 1.0

    return (
        (x_train - mean) / std,
        (x_valid - mean) / std,
        (x_test - mean) / std,
    )


def iterate_minibatches(x, y, batch_size=32, shuffle=True, seed=None):
    """이미지와 정답을 배치 단위로 반환한다. 마지막 남은 데이터도 포함한다."""
    if len(x) != len(y):
        raise ValueError("이미지와 정답의 개수가 같아야 합니다.")
    if batch_size <= 0:
        raise ValueError("batch_size는 양수여야 합니다.")

    indices = np.arange(len(x))
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)

    for start in range(0, len(x), batch_size):
        batch_indices = indices[start:start + batch_size]
        yield x[batch_indices], y[batch_indices]


if __name__ == "__main__":
    x, y = load_dataset()
    print(f"전체 이미지: {x.shape}, 정답: {y.shape}")
    assert x.shape == (len(y), 1, 32, 32)
    assert x.dtype == np.float32 and y.dtype == np.int64
    assert 0 <= x.min() <= x.max() <= 1

    train, valid, test = split_dataset(x, y)
    x_train, y_train = train
    print(f"학습: {len(train[0])}, 검증: {len(valid[0])}, 테스트: {len(test[0])}")
    assert len(train[0]) + len(valid[0]) + len(test[0]) == len(x)

    batch_count = 0
    sample_count = 0
    last_batch_size = 0
    for x_batch, y_batch in iterate_minibatches(x_train, y_train, seed=42):
        assert 0 < len(x_batch) == len(y_batch) <= 32
        batch_count += 1
        sample_count += len(x_batch)
        last_batch_size = len(x_batch)
        if batch_count == 1:
            print(f"첫 배치 이미지: {x_batch.shape}, 정답: {y_batch.shape}")

    assert sample_count == len(x_train)
    print(f"총 {batch_count}개 배치, 마지막 배치 {last_batch_size}장")
    print("로드·분할·배치 기본 확인 완료")
