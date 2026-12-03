"""
Ідентифікація бінарних зображень 6 цифр (0-5), заданих матрицею растра 25x25,
за допомогою штучної нейронної мережі в «сирому» вигляді матричних операцій.
Для кожної цифри формується набір різних варіантів зображень (різні шрифти, зсуви, повороти, товщина ліній).
"""

import os
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DIGITS = ["0", "1", "2", "3", "4", "5"]
IMG_SIZE = 25
INPUT_SIZE = IMG_SIZE * IMG_SIZE
DATASET_DIR = "digits_dataset"

FONT_CANDIDATES = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/calibri.ttf",
    "C:/Windows/Fonts/calibrib.ttf",
    "C:/Windows/Fonts/times.ttf",
    "C:/Windows/Fonts/timesbd.ttf",
    "C:/Windows/Fonts/cour.ttf",
    "C:/Windows/Fonts/consola.ttf",
    "C:/Windows/Fonts/verdana.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
    "C:/Windows/Fonts/georgia.ttf",
    "C:/Windows/Fonts/trebuc.ttf",
]


def get_available_fonts():
    fonts = [f for f in FONT_CANDIDATES if os.path.exists(f)]
    if not fonts:
        raise FileNotFoundError("Не знайдено жодного системного шрифту для генерації зображень.")
    return fonts


def render_digit_binary(digit_char, font_path, font_size, dx, dy, angle, noise_prob, rng):
    """Рендерить одне бінарне зображення цифри розміром 25x25 (0 - фон, 1 - штрих)."""
    img = Image.new("L", (IMG_SIZE, IMG_SIZE), color=0)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_path, font_size)

    bbox = draw.textbbox((0, 0), digit_char, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (IMG_SIZE - tw) / 2.0 - bbox[0] + dx
    y = (IMG_SIZE - th) / 2.0 - bbox[1] + dy
    draw.text((x, y), digit_char, fill=255, font=font)

    if angle != 0:
        img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=0)

    arr = np.asarray(img, dtype=np.float64)
    binary = (arr > 100).astype(np.float64)

    if noise_prob > 0:
        flip_mask = rng.random(binary.shape) < noise_prob
        binary[flip_mask] = 1.0 - binary[flip_mask]

    return binary


def generate_dataset(samples_per_digit=20, seed=42):
    """Створює набір бінарних зображень 25x25 для 6 цифр та зберігає у digits_dataset/."""
    rng = np.random.default_rng(seed)
    fonts = get_available_fonts()

    for d in DIGITS:
        os.makedirs(os.path.join(DATASET_DIR, d), exist_ok=True)
        for idx in range(samples_per_digit):
            font_path = fonts[idx % len(fonts)]
            font_size = int(rng.integers(19, 24))
            dx = int(rng.integers(-1, 2))
            dy = int(rng.integers(-1, 2))
            angle = float(rng.uniform(-4.0, 4.0))
            noise_prob = 0.015 if idx % 3 == 0 else 0.0

            binary = render_digit_binary(d, font_path, font_size, dx, dy, angle, noise_prob, rng)
            img_out = Image.fromarray((binary * 255).astype(np.uint8), mode="L")
            img_out.save(os.path.join(DATASET_DIR, d, f"{d}_{idx:02d}.png"))


def load_dataset(train_ratio=0.75, seed=42):
    """Зчитує бінарні зображення з digits_dataset/ та ділить на train/test вибірки."""
    x_train_list, y_train_list = [], []
    x_test_list, y_test_list = [], []
    rng = np.random.default_rng(seed)

    for class_idx, d in enumerate(DIGITS):
        folder = os.path.join(DATASET_DIR, d)
        files = sorted(f for f in os.listdir(folder) if f.endswith(".png"))
        perm = rng.permutation(len(files))
        split = int(len(files) * train_ratio)

        for pos, file_idx in enumerate(perm):
            img = Image.open(os.path.join(folder, files[file_idx])).convert("L")
            arr = (np.asarray(img, dtype=np.float64) > 127).astype(np.float64).reshape(-1)
            label = np.zeros(len(DIGITS), dtype=np.float64)
            label[class_idx] = 1.0

            if pos < split:
                x_train_list.append(arr)
                y_train_list.append(label)
            else:
                x_test_list.append(arr)
                y_test_list.append(label)

    x_train = np.array(x_train_list, dtype=np.float64)
    y_train = np.array(y_train_list, dtype=np.float64)
    x_test = np.array(x_test_list, dtype=np.float64)
    y_test = np.array(y_test_list, dtype=np.float64)
    return x_train, y_train, x_test, y_test


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def sigmoid_deriv(a):
    return a * (1.0 - a)


def init_weights(input_size=INPUT_SIZE, hidden_size=64, output_size=6, seed=42):
    rng = np.random.default_rng(seed)
    w1 = rng.normal(0.0, np.sqrt(1.0 / input_size), size=(input_size, hidden_size))
    b1 = np.zeros((1, hidden_size))
    w2 = rng.normal(0.0, np.sqrt(1.0 / hidden_size), size=(hidden_size, output_size))
    b2 = np.zeros((1, output_size))
    return w1, b1, w2, b2


def forward(x, w1, b1, w2, b2):
    z1 = x @ w1 + b1
    a1 = sigmoid(z1)
    z2 = a1 @ w2 + b2
    a2 = sigmoid(z2)
    return a1, a2


def train(x_train, y_train, x_test, y_test, alpha=1.5, epochs=1500, reg=0.001, seed=42):
    w1, b1, w2, b2 = init_weights(x_train.shape[1], 64, y_train.shape[1], seed=seed)
    loss_history = []
    train_acc_history = []
    test_acc_history = []
    n = x_train.shape[0]

    for _ in range(epochs):
        a1, a2 = forward(x_train, w1, b1, w2, b2)
        loss = np.mean((a2 - y_train) ** 2)
        train_acc = np.mean(np.argmax(a2, axis=1) == np.argmax(y_train, axis=1)) * 100.0

        _, test_out = forward(x_test, w1, b1, w2, b2)
        test_acc = np.mean(np.argmax(test_out, axis=1) == np.argmax(y_test, axis=1)) * 100.0

        loss_history.append(loss)
        train_acc_history.append(train_acc)
        test_acc_history.append(test_acc)

        d2 = (a2 - y_train) * sigmoid_deriv(a2) / n
        d1 = (d2 @ w2.T) * sigmoid_deriv(a1)

        w2 -= alpha * (a1.T @ d2 + reg * w2)
        b2 -= alpha * np.sum(d2, axis=0, keepdims=True)
        w1 -= alpha * (x_train.T @ d1 + reg * w1)
        b1 -= alpha * np.sum(d1, axis=0, keepdims=True)

    return w1, b1, w2, b2, loss_history, train_acc_history, test_acc_history


def predict(x, w1, b1, w2, b2):
    _, out = forward(x, w1, b1, w2, b2)
    return np.argmax(out, axis=1), np.max(out, axis=1), out


def add_noise(x, flip_bits=15, seed=123):
    rng = np.random.default_rng(seed)
    noisy = x.copy()
    for i in range(noisy.shape[0]):
        idx = rng.choice(noisy.shape[1], size=flip_bits, replace=False)
        noisy[i, idx] = 1.0 - noisy[i, idx]
    return noisy


def save_plots(loss_hist, train_acc_hist, test_acc_hist, x_test, y_test, pred_test):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(loss_hist, color="tab:red")
    axes[0].set_title("Функція втрат (MSE)")
    axes[0].set_xlabel("Епоха")
    axes[0].set_ylabel("MSE")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(train_acc_hist, label="Train", color="tab:blue")
    axes[1].plot(test_acc_hist, label="Test", color="tab:green")
    axes[1].set_title("Точність класифікації (%)")
    axes[1].set_xlabel("Епоха")
    axes[1].set_ylabel("Точність, %")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("training_metrics.png", dpi=150)
    plt.close(fig)

    # Візуалізація по 2 тестових зображення на кожну з 6 цифр
    fig, axes = plt.subplots(2, 6, figsize=(16, 9))
    y_true = np.argmax(y_test, axis=1)
    for d_idx in range(6):
        idxs = np.where(y_true == d_idx)[0][:2]
        for row, sample_idx in enumerate(idxs):
            axes[row, d_idx].imshow(x_test[sample_idx].reshape(IMG_SIZE, IMG_SIZE), cmap="binary")
            axes[row, d_idx].set_title(f"Справжнє значення: {DIGITS[d_idx]}\nПрогнозоване значення: {DIGITS[pred_test[sample_idx]]}")
            axes[row, d_idx].axis("off")

    fig.subplots_adjust(
        left=0.02,
        right=0.98,
        top=0.90,
        bottom=0.04,
        wspace=0.35,
        hspace=0.45
    )
    plt.savefig("predictions.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    generate_dataset(samples_per_digit=50, seed=42)
    x_train, y_train, x_test, y_test = load_dataset(train_ratio=0.8, seed=42)

    print(f"Розмір растра: {IMG_SIZE}x{IMG_SIZE} ({INPUT_SIZE} пікселів)")
    print(f"Навчальна вибірка: {x_train.shape[0]} зображень | Тестова вибірка: {x_test.shape[0]} зображень")

    t0 = time.perf_counter()
    w1, b1, w2, b2, loss_hist, train_acc_hist, test_acc_hist = train(
        x_train, y_train, x_test, y_test, alpha=1.5, epochs=2000, reg=0.0002, seed=42
    )
    train_time = time.perf_counter() - t0

    print(f"Час навчання: {train_time:.4f} с")
    print(f"Початкова MSE: {loss_hist[0]:.6f} | Фінальна MSE: {loss_hist[-1]:.6f}")
    print(f"Точність на навчальній вибірці: {train_acc_hist[-1]:.2f}%")

    t1 = time.perf_counter()
    pred_test, conf_test, _ = predict(x_test, w1, b1, w2, b2)

    y_test_idx = np.argmax(y_test, axis=1)
    test_acc = np.mean(pred_test == y_test_idx) * 100.0
    print(f"Точність на тестовій вибірці ({len(y_test_idx)} зображень): {test_acc:.2f}%\n")

    print("--- Точність по кожній цифрі на тестовій вибірці ---")
    for i, d in enumerate(DIGITS):
        mask = y_test_idx == i
        cls_acc = np.mean(pred_test[mask] == y_test_idx[mask]) * 100.0
        avg_conf = np.mean(conf_test[mask])
        print(f"Цифра '{d}': точність = {cls_acc:.2f}% ({np.sum(pred_test[mask] == i)}/{np.sum(mask)}), середня впевненість = {avg_conf:.4f}")

    print("\n--- Перевірка стійкості до шуму на тестовій вибірці ---")
    for bits in (10, 20, 30):
        x_noisy = add_noise(x_test, flip_bits=bits, seed=200 + bits)
        pred_noisy, _, _ = predict(x_noisy, w1, b1, w2, b2)
        noisy_acc = np.mean(pred_noisy == y_test_idx) * 100.0
        pct = bits / INPUT_SIZE * 100.0
        print(f"Спотворення {bits} пікс. ({pct:.1f}%): точність = {noisy_acc:.2f}%")

    save_plots(loss_hist, train_acc_hist, test_acc_hist, x_test, y_test, pred_test)
    print("\nГрафіки збережено у training_metrics.png та predictions.png")
