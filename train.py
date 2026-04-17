# ==========================================
# FAKE CURRENCY DETECTION - TRAINING (FINAL)
# ==========================================

import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import classification_report, confusion_matrix

# CONFIG
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15

TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/val"

# LOAD DATA
def load_data():
    train_gen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True
    )

    val_gen = ImageDataGenerator(rescale=1./255)

    train_data = train_gen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary'
    )

    val_data = val_gen.flow_from_directory(
        VAL_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=False
    )

    print("Class Mapping:", train_data.class_indices)

    return train_data, val_data

# BUILD MODEL
def build_model():
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224,224,3))

    # Freeze most layers, unfreeze last 20
    for layer in base_model.layers[:-20]:
        layer.trainable = False
    for layer in base_model.layers[-20:]:
        layer.trainable = True

    x = base_model.output
    x = Flatten()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    output = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=base_model.input, outputs=output)

    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model

# TRAIN
def train(model, train_data, val_data):
    early_stop = EarlyStopping(patience=3, restore_best_weights=True)

    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS,
        callbacks=[early_stop]
    )
    return history

# EVALUATE
def evaluate(model, val_data):
    val_data.reset()
    preds = model.predict(val_data)
    preds = (preds > 0.5).astype(int)

    print("\nClassification Report:\n")
    print(classification_report(val_data.classes, preds))

    print("\nConfusion Matrix:\n")
    print(confusion_matrix(val_data.classes, preds))

# PLOT
def plot(history):
    plt.plot(history.history['accuracy'], label='Train')
    plt.plot(history.history['val_accuracy'], label='Val')
    plt.legend()
    plt.title("Accuracy")
    plt.show()

# SAVE
def save(model):
    model.save("model.h5")   # ✅ SAME NAME AS APP
    print("✅ Model saved as model.h5")

# MAIN
def main():
    train_data, val_data = load_data()
    model = build_model()

    history = train(model, train_data, val_data)
    evaluate(model, val_data)
    plot(history)
    save(model)

if __name__ == "__main__":
    main()