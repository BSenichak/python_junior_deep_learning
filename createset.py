# Імпортуємо бібліотеку OpenCV для роботи із зображеннями
import cv2

# Імпортуємо модуль os для роботи з файловою системою (теки, файли, шляхи)
import os

# Імпортуємо random для перемішування даних
import random

# Імпортуємо pickle для збереження та завантаження об'єктів Python у файл
import pickle

# tqdm використовується для красивого прогрес-бара в консолі
from tqdm import tqdm

# numpy — бібліотека для роботи з масивами та числовими даними
import numpy as np


class CreateTrainData:
    """
    Клас для створення тренувальних даних з набору зображень.

    Структура теки має бути такою:
    train/
        class_1/
            img1.jpg
            img2.jpg
        class_2/
            img1.jpg
            img2.jpg
    """

    def __init__(self, train_directory, image_size):
        """
        Конструктор класу.

        :param train_directory: шлях до головної теки з тренувальними даними
        :param image_size: розмір, до якого буде приведене кожне зображення
        """

        # Зберігаємо шлях до теки з даними
        self.train_directory = train_directory

        # Зберігаємо бажаний розмір зображень (image_size x image_size)
        self.image_size = image_size

        # Список назв класів (назви підпапок)
        self.class_names = []

        # Перевіряємо, чи існує файл з уже збереженими X-даними
        if not os.path.isfile("X.pickle"):
            # Якщо файлу немає — створюємо список класів
            self.create_class_names()

            # Створюємо тренувальні дані
            self.create_training_data()
        else:
            # Якщо файл існує — повідомляємо користувача
            print("Train data exists!")


    def create_class_names(self):
        """
        Метод отримує назви всіх класів
        (назви папок у train_directory)
        """

        # Проходимося по всіх елементах у train_directory
        for folder_name in os.listdir(self.train_directory):
            # Додаємо назву папки як назву класу
            self.class_names.append(folder_name)


    def create_training_data(self):
        """
        Метод створює X та y:
        X — зображення
        y — відповідні мітки класів
        """

        # Тимчасовий список для зберігання зображень і міток
        training_data = []

        # Проходимося по кожній папці (класу)
        for class_name in os.listdir(self.train_directory):

            # Формуємо повний шлях до папки класу
            path_to_class = os.path.join(self.train_directory, class_name)

            # Отримуємо числову мітку класу
            class_index = self.class_names.index(class_name)

            # Проходимося по кожному файлу зображення у папці
            for image_name in tqdm(os.listdir(path_to_class)):

                # Формуємо повний шлях до зображення
                image_path = os.path.join(path_to_class, image_name)

                # Зчитуємо зображення з диска
                image = cv2.imread(image_path)

                # Якщо зображення не зчиталося — пропускаємо файл
                if image is None:
                    continue

                # Змінюємо розмір зображення до заданого
                image = cv2.resize(
                    image,
                    (self.image_size, self.image_size)
                )

                # Нормалізуємо значення пікселів (0–255 → 0–1)
                image = image / 255.0

                # Додаємо пару: (зображення, мітка класу)
                training_data.append([image, class_index])

        # Перемішуємо дані, щоб класи не йшли підряд
        random.shuffle(training_data)

        # Створюємо окремі списки для X та y
        X = []
        y = []

        # Розділяємо дані на зображення та мітки
        for image, class_index in training_data:
            X.append(image)
            y.append(class_index)

        # Перетворюємо списки у numpy-масиви
        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.int64)

        # Зберігаємо X у файл
        with open("X.pickle", "wb") as file:
            pickle.dump(X, file)

        # Зберігаємо y у файл
        with open("y.pickle", "wb") as file:
            pickle.dump(y, file)

        # Зберігаємо назви класів
        with open("classes.pickle", "wb") as file:
            pickle.dump(self.class_names, file)