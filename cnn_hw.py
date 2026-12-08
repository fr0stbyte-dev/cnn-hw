#This file was created in Google colab

import tensorflow as tf
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

print("TensorFlow Version:", tf.__version__)

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
DATA_DIR = "/content/dataset"

TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")

print("Image size:", IMG_SIZE)
print("Batch size:", BATCH_SIZE)
print("Dataset path:", DATA_DIR)

from google.colab import files

uploaded = files.upload()

import zipfile

with zipfile.ZipFile("dataset.zip", "r") as zip_ref:
    zip_ref.extractall()

import os

print(os.listdir("dataset"))

X_train = []
y_train = []

class_names = os.listdir(TRAIN_DIR)
class_names.sort()

for label, folder in enumerate(class_names):
    path = os.path.join(TRAIN_DIR, folder)

    for img_name in os.listdir(path):
        img_path = os.path.join(path, img_name)

        img = cv2.imread(img_path)

        if img is not None:
            img = cv2.resize(img, IMG_SIZE)
            X_train.append(img)
            y_train.append(label)

X_train = np.array(X_train)
y_train = np.array(y_train)

X_test = []
y_test = []

for label, folder in enumerate(class_names):
    path = os.path.join(TEST_DIR, folder)

    for img_name in os.listdir(path):
        img_path = os.path.join(path, img_name)

        img = cv2.imread(img_path)

        if img is not None:
            img = cv2.resize(img, IMG_SIZE)
            X_test.append(img)
            y_test.append(label)

X_test = np.array(X_test)
y_test = np.array(y_test)

print("Training images:", X_train.shape)
print("Training labels:", y_train.shape)

print("Testing images:", X_test.shape)
print("Testing labels:", y_test.shape)

print("Classes:", class_names)

X_train = X_train / 255.0
X_test = X_test / 255.0

model = tf.keras.models.Sequential([

    tf.keras.layers.Conv2D(32, (3, 3), activation='relu',
                           input_shape=(128, 128, 3)),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation='relu'),

    tf.keras.layers.Dense(1, activation='sigmoid')

])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=15,
    batch_size=32
)

loss, accuracy = model.evaluate(X_test, y_test)

print("Test Accuracy:", accuracy)
print("Test Loss:", loss)

plt.figure(figsize=(8,5))

plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')

plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.show()

from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score

y_pred = model.predict(X_test)

y_pred = (y_pred > 0.5).astype(int)

cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

model.save("my_cnn_model.keras")

plt.figure(figsize=(6, 5))

plt.imshow(cm, cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.xticks([0, 1], class_names)
plt.yticks([0, 1], class_names)

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha='center', va='center')

plt.colorbar()
plt.show()

index = 0

prediction = model.predict(X_test[index:index+1])

if prediction[0][0] > 0.5:
    result = class_names[1]
else:
    result = class_names[0]

plt.imshow(cv2.cvtColor(
    (X_test[index] * 255).astype(np.uint8),
    cv2.COLOR_BGR2RGB
))

plt.title("Predicted: " + result)
plt.axis("off")
plt.show()

from google.colab import files

files.download("brain_tumor_cnn.keras")
