import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from urllib.request import urlretrieve


def load_mnist():
    path = Path(__file__).with_name("mnist.npz")

    if not path.exists():
        print("Скачиваем MNIST...", flush=True)
        url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
        temp_path = path.with_suffix(".npz.part")
        urlretrieve(url, temp_path)
        temp_path.replace(path)

    with np.load(path, allow_pickle=False) as data:
        return (data["x_train"], data["y_train"]), (data["x_test"], data["y_test"])


class AI:
    def __init__(self):
        self.weight_input_hidden = np.random.randn(28 * 28, 128) * 0.01
        self.weight_hidden_output = np.random.randn(128, 10) * 0.01
        self.lr = 0.01

    def forward_propagation(self, x):
        self.x = x.reshape(1, -1) / 255.0
        self.hidden = self.relu(self.x @ self.weight_input_hidden)
        output = self.softmax(self.hidden @ self.weight_hidden_output)
        return output

    def predict(self, x):
        output = self.forward_propagation(x)
        return np.argmax(output)

    def back_propagation(self, output, y_true):

        y = self.one_hot_encoding(y_true)

        delta_output = output - y

        delta_hidden = delta_output @ self.weight_hidden_output.T

        relu_derivative = self.hidden > 0

        delta_hidden = delta_hidden * relu_derivative

        gradient_input_hidden = self.x.T @ delta_hidden

        gradient_hidden_output = self.hidden.T @ delta_output

        self.weight_input_hidden -= self.lr * gradient_input_hidden

        self.weight_hidden_output -= self.lr * gradient_hidden_output

    def one_hot_encoding(self, y_true):
        one_hot = np.zeros(10)
        one_hot[y_true] = 1
        return one_hot

    def relu(self, z):
        return np.maximum(0, z)

    def softmax(self, z):
        exp_z = np.exp(z - np.max(z))
        return exp_z / np.sum(exp_z)

    def cross_entropy(self, output, y_true):
        probability = output[0, y_true]
        probability = max(probability, 1e-12)
        loss = -np.log(probability)
        return loss


def main():
    (X_train, Y_train), (X_test, Y_test) = load_mnist()

    np.random.seed(42)
    ai = AI()

    # Обучение по одной картинке
    print("Начинаем обучение на", len(X_train), "картинках", flush=True)
    total_loss = 0
    for i in range(len(X_train)):
        output = ai.forward_propagation(X_train[i])
        total_loss += ai.cross_entropy(output, Y_train[i])
        ai.back_propagation(output, Y_train[i])
        if (i + 1) % 10000 == 0:
            print(f"Обработано {i + 1} из {len(X_train)} картинок", flush=True)

    print("Средняя ошибка за эпоху", total_loss / len(X_train))

    # Проверка точности без изменения весов
    correct = 0
    for i in range(len(X_test)):
        if ai.predict(X_test[i]) == Y_test[i]:
            correct += 1

    print("Правильных ответов", correct, "из", len(X_test))
    print("Точность", correct / len(X_test) * 100, "%")

    # Проверка одной картинки
    index = 0
    print("Прогноз сети", ai.predict(X_test[index]))
    print("Правильный ответ", Y_test[index])

    plt.imshow(X_test[index], cmap="gray")
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    main()
