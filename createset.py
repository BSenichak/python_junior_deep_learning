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
    
        for class_name in os.listdir(self.train_directory):
            path = os.path.join(self.train_directory, class_name)
            class_index = self.class_names.index(class_name)
    
            for img_name in tqdm(os.listdir(path)):
                img_path = os.path.join(path, img_name)
    
                image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if image is None:
                    continue
                
                image = cv2.resize(image, (self.image_size, self.image_size))
                training_data.append([image, class_index])
    
        random.shuffle(training_data)
    
        X = [img for img, _ in training_data]
        y = [label for _, label in training_data]
    
        with open("X.pickle", "wb") as f:
            pickle.dump(X, f)
    
        with open("y.pickle", "wb") as f:
            pickle.dump(y, f)

