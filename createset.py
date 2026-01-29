import cv2    # робота з зображеннями
import os     # робота з теками та файлами
import random
import pickle  # збереження та завантаження даних
from tqdm import tqdm
import numpy as np


class CreateTrainData:
    def __init__(self, train_directory, image_size):
        self.train_directory = train_directory  # Головна тека з зображеннями
        self.image_size = image_size            # Розмір зображень
        # Імена класів (клас зображення)
        self.class_names = []
        if not os.path.isfile("./X.pickle"):
            self.create_class_names()
            self.create_training_data()
        else:
            print("Train data exists!")

    def create_class_names(self):
        for folder_name in os.listdir(self.train_directory):
            self.class_names.append(folder_name)

    def create_training_data(self):
        training_data = []
        for number_directory in os.listdir(self.train_directory):
            path_to_image = os.path.join(
                self.train_directory, number_directory)
            class_index = self.class_names.index(number_directory)

            for number_image in tqdm(os.listdir(path_to_image)):
                image_path = os.path.join(path_to_image, number_image)
                image = cv2.imread(image_path)
                image_array = cv2.resize(image, (self.image_size, self.image_size)) # type: ignore
                training_data.append([image_array, class_index])
        random.shuffle(training_data)
        X = []
        y = []
        for image_array, class_index in training_data:
            X.append(image_array)
            y.append(class_index)

        with open("X.pickle", "wb") as file:
            pickle.dump(X, file)

        with open("y.pickle", "wb") as file:
            pickle.dump(y, file)
