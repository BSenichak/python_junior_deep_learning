import matplotlib.pyplot as plt  # Візуалізація даних
import pickle  # Завантаження датасету
import numpy  # Робота з масивами
import keras

with open("X.pickle", "rb") as file:
    X_train = pickle.load(file)

with open("y.pickle", "rb") as file:
    y_train = pickle.load(file)

X_train = numpy.array(X_train).reshape(-1, 28, 28, 1)
y_train = numpy.array(y_train)
X_train = keras.utils.normalize(X_train, axis=1)

model = keras.models.Sequential()
model.add(keras.layers.Flatten(input_shape=X_train.shape[1:]))
model.add(keras.layers.Dense(128, activation="relu"))
model.add(keras.layers.Dense(128, activation="relu"))
model.add(keras.layers.Dense(10, activation="softmax"))

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

history = model.fit(X_train, y_train, epochs=3)
model.save("myModel.keras")

# Візуалізація точності
plt.plot(history.history['accuracy'])
plt.title('Model accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.show()

# Візуалізація втрат
plt.plot(history.history['loss'])
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.show()
