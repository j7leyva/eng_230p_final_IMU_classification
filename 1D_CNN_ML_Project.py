import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from keras.models import Sequential
from keras import layers, regularizers
from keras.callbacks import EarlyStopping
from keras.layers import Conv1D, MaxPooling1D, Flatten, Dense


data_dir = Path("/Users/stevenvu/Desktop/Machine Learning Project CNN/UCI HAR Dataset")

channels = [
    "total_acc_x", "total_acc_y", "total_acc_z",
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
]

def load_data(split):
    folder = data_dir / split

    signals = []

    for channel in channels:
        filename = f"{channel}_{split}.txt"
        path = folder / "Inertial Signals" / filename
        readings = np.loadtxt(path, dtype=np.float32)
        signals.append(readings)

    X = np.stack(signals, axis=-1)  # (windows, time steps, channels)
    y = np.loadtxt(folder / f"y_{split}.txt", dtype=int) - 1  # Labels 0–5
    subjects = np.loadtxt(folder / f"subject_{split}.txt", dtype=int)

    return (X, y, subjects)

X_train, y_train, train_subjects = load_data("train")
X_test, y_test, test_subjects = load_data("test")


# create an input layer
input_layer = tf.keras.layers.Input(shape=(128, 9)) 

#validation data

# CNN model building

#normalizer = layers.Normalization(axis=-1)
#normalizer.adapt(X_train)

model = tf.keras.Sequential([
    input_layer, # input layer
    #normalizer, #normalization
    layers.Conv1D(filters=10, kernel_size = 10, activation='relu'), # convolutional layer
    # filter is the number of filters we want to apply
    layers.Conv1D(filters=10, kernel_size = 3, activation='relu'), # convolutional layer
    # kernel is the size of window/filter moving over the image
    layers.MaxPooling1D(), # pooling layer

    layers.Conv1D(filters=10, kernel_size = 3, activation='relu'), # convolutional layer
    layers.Conv1D(filters=10, kernel_size = 3, activation='relu'), # convolutional layer
    layers.MaxPooling1D(), # pooling layer

    layers.Flatten(), # flatten layer
    layers.Dropout(0.4),
    layers.Dense(6, activation='softmax', kernel_regularizer=regularizers.l2(l2=0)) #regularization with L2 norm
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
history = model.fit(X_train, y_train, validation_split=0.2, epochs=100, batch_size=64, callbacks=[early_stopping])


test_loss, test_acc = model.evaluate(X_test, y_test, verbose=2)

#print(test_acc)

pred = model.predict(X_test, verbose=0).argmax(axis=1)

plt.plot(history.history['accuracy'], label='train_accuracy')
plt.plot(history.history['val_accuracy'], label='val_accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend(loc='lower right')

class_names = [
    "Walking", "Upstairs", "Downstairs",
    "Sitting", "Standing", "Laying"
]

# Same validation samples used by validation_split=0.2
split_index = int(len(X_train) * 0.8)
X_val = X_train[split_index:]
y_val = y_train[split_index:]

# Predictions from the model's restored best weights
val_pred = model.predict(X_val, verbose=0).argmax(axis=1)
test_pred = pred  # Already calculated in your code

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

for ax, y_true, y_pred, name in [
    (axes[0], y_val, val_pred, "Validation"),
    (axes[1], y_test, test_pred, "Test")
]:
    cm = np.zeros((6, 6), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)

    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax, label="Number of samples")

    accuracy = np.mean(y_true == y_pred)

    ax.set(
        xticks=np.arange(6),
        yticks=np.arange(6),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted activity",
        ylabel="Actual activity",
        title=f"{name} Confusion Matrix\nAccuracy: {accuracy:.2%}"
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    for actual in range(6):
        for predicted in range(6):
            ax.text(
                predicted, actual, str(cm[actual, predicted]),
                ha="center", va="center",
                color="white"
                if cm[actual, predicted] > cm.max() / 2
                else "black"
            )

plt.tight_layout()
plt.show()