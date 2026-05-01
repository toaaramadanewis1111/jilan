import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os

# ======================
# PATHS
# ======================
dataset_dir = r"C:\Users\toaa ramadan\Desktop\comp vision project\final_project_cv-main\hiero"
model_path = r"C:\Users\toaa ramadan\Desktop\comp vision project\final_project_cv-main\hieroglyphs_cnn.h5"
labels_path = r"C:\Users\toaa ramadan\Desktop\comp vision project\final_project_cv-main\hieroglyphs_labels.txt"

# ======================
# DATA
# ======================
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_gen = datagen.flow_from_directory(
    dataset_dir,
    target_size=(64, 64),
    batch_size=32,
    class_mode="categorical",
    subset="training"
)

val_gen = datagen.flow_from_directory(
    dataset_dir,
    target_size=(64, 64),
    batch_size=32,
    class_mode="categorical",
    subset="validation"
)

# ======================
# MODEL
# ======================
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(64,64,3)),
    tf.keras.layers.Conv2D(32, (3,3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Conv2D(64, (3,3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Conv2D(128, (3,3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(256, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(len(train_gen.class_indices), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ======================
# TRAINING
# ======================
history = model.fit(
    train_gen,
    epochs=15,
    validation_data=val_gen
)

# ======================
# SAVE MODEL
# ======================
model.save(model_path)

with open(labels_path, "w") as f:
    for cls, idx in train_gen.class_indices.items():
        f.write(f"{idx}:{cls}\n")

print("✅ Model saved")
print("✅ Labels saved")


# ==========================================================
# 🧠 SEGMENTATION + PREDICTION VISUALIZATION
# ==========================================================

def fake_segmentation(img):
    """Simple segmentation using edge detection (demo purpose)"""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    return edges


def predict_and_show(image_path):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (64, 64))

    # normalize for model
    x = img_resized / 255.0
    x = np.expand_dims(x, axis=0)

    # prediction
    preds = model.predict(x)
    class_id = np.argmax(preds)

    with open(labels_path, "r") as f:
        labels = [line.strip().split(":")[1] for line in f.readlines()]

    label = labels[class_id]

    # segmentation
    seg = fake_segmentation(img)

    # ======================
    # DISPLAY
    # ======================
    plt.figure(figsize=(12,4))

    plt.subplot(1,3,1)
    plt.imshow(img)
    plt.title("Original Image")

    plt.subplot(1,3,2)
    plt.imshow(seg, cmap="gray")
    plt.title("Segmentation (Edges)")

    plt.subplot(1,3,3)
    plt.text(0.1, 0.5, label, fontsize=16)
    plt.axis("off")
    plt.title("Prediction")

    plt.show()

    print("📜 Predicted Hieroglyph:", label)


# مثال استخدام بعد التدريب
# predict_and_show("test.jpg")