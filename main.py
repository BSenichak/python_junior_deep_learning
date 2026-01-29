from createset import CreateTrainData

TRAIN_DIRECTORY = "./data/training"  # Тека з зображеннями для тренування
IMAGE_SIZE = 28  # Розмір зображень (28х28)

CreateTrainData(TRAIN_DIRECTORY, IMAGE_SIZE)
