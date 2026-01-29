from createset import CreateTrainData
import keras
import numpy
import cv2
import os
import random

TRAIN_DIRECTORY = "./data/training"  # Тека з зображеннями для тренування
IMAGE_SIZE = 28  # Розмір зображень (28х28)

# CreateTrainData(TRAIN_DIRECTORY, IMAGE_SIZE)

def prepare_image(filepath):
   image = cv2.imread(filepath)
   image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) # type: ignore
   image_array = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
   cv2.imshow("image", image)
   return image_array.reshape(-1, IMAGE_SIZE, IMAGE_SIZE, 1)

def predict():
   model_filepath = "./myModel.keras"
   if os.path.isfile(model_filepath):
       model = keras.models.load_model(model_filepath)
       base_path = "./data/testing"

       folders = []
       for f in os.listdir(base_path):
           if os.path.isdir(os.path.join(base_path, f)):
               folders.append(f)
       random_folder = random.choice(folders)
       folder_path = os.path.join(base_path, random_folder)

       files = []
       for f in os.listdir(folder_path):
           if os.path.isfile(os.path.join(folder_path, f)):
               files.append(f)
       random_file = random.choice(files)

       random_filepath = os.path.join(folder_path, random_file)
       image = prepare_image(random_filepath)
       prediction = model.predict(image) # type: ignore
       class_prediction = numpy.argmax(prediction)
       print(class_prediction)
       cv2.waitKey(0)
   else:
       raise Exception("Model not found")
predict()
