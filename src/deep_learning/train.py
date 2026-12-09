import numpy as np

from deep_learning.data import (
    iterate_minibatches,
    load_dataset,
    split_dataset,
    standardize_pixels,
)
from deep_learning.model import SimpleConvNet
from deep_learning.optimizers import SGD


def main():
    """1. 학습 설정"""
    np.random.seed(42)
    epochs = 10
    batch_size = 32
    learning_rate = 0.01

    """2. 데이터 불러오기"""
    x, y = load_dataset()

    """3. 정답 레이블 0~17로 변환"""
    labels, y = np.unique(y, return_inverse=True)
    assert len(labels) == 18

    """4. 데이터 분할 80|10|10"""
    train, valid, test = split_dataset(x,y)

    x_train, t_train = train
    x_valid, t_valid = valid
    x_test, t_test = test
    x_train, x_valid, x_test = standardize_pixels(x_train, x_valid, x_test)

    
    """5. 모델 및 optimizer 생성"""
    model = SimpleConvNet(output_size = 18, weight_init_std=0.1)
    optimizer = SGD(lr=learning_rate)

    """6. 학습결과 기록"""
    loss_list = []
    accuracy_list = []

    """7. 반복 학습 10회"""
    for epoch in range(epochs):
        total_loss = 0

        for x_batch, t_batch in iterate_minibatches(
            x_train, t_train,
            batch_size = batch_size,
            shuffle = True,
            seed = 42 + epoch
            ):
            """순전파, 역전파"""
            grads = model.gradient(x_batch, t_batch)
            """평균 로스"""
            loss = model.last_layer.loss
            """SGD"""
            optimizer.update(model.params, grads)
            """총 로스"""
            total_loss += loss*len(t_batch)

    
        """에포크 당 평균 로스 계산"""
        avg_loss = total_loss/len(x_train)
        loss_list.append(avg_loss)

        """검증 정확도 계산"""
        val_acc = model.accuracy(x_valid, t_valid, batch_size)
        accuracy_list.append(val_acc)
        print(f"Epoch {epoch+1}/{epochs} | "
              f"Loss: {avg_loss:.5f} | "
              f"Validation Acuracy: {val_acc:.2%}")

    """8. 최종 테스트 정확도 저장"""
    test_acc = model.accuracy(x_test, t_test, batch_size)
    print(f"Test Accuracy: {test_acc:.2%}")

    """9. 학습 결과 저장"""
    np.savez("training_result.npz",
             loss = loss_list,
             accuracy = accuracy_list,
             test_accuracy = test_acc,
             labels = labels)

if __name__ == "__main__":
    main()


