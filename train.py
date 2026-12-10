import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight


dataset_dir = r"D:\My Projects\Banana Ripeness Project\Banana Ripeness Classification Dataset"

train_dir = os.path.join(dataset_dir, "train")
valid_dir = os.path.join(dataset_dir, "valid")

model_path = "banana_ripeness_model.keras"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20
NUM_CLASSES = 5
SEED = 42


if not os.path.exists(train_dir):
    raise FileNotFoundError(
        f"Training folder not found: {train_dir}"
    )

if not os.path.exists(valid_dir):
    raise FileNotFoundError(
        f"Validation folder not found: {valid_dir}"
    )


print("\nDataset paths:")
print("Train:", train_dir)
print("Validation:", valid_dir)


train_datagen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input,
    rotation_range=30,
    width_shift_range=0.20,
    height_shift_range=0.20,
    shear_range=0.15,
    zoom_range=0.25,
    brightness_range=[0.8, 1.2],
    horizontal_flip=True,
    fill_mode="nearest"
)


valid_datagen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input
)


train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True,
    seed=SEED
)


valid_generator = valid_datagen.flow_from_directory(
    valid_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)


print("\nClass indices:")
print(train_generator.class_indices)

print("\nNumber of classes detected:", train_generator.num_classes)


if train_generator.num_classes != NUM_CLASSES:
    raise ValueError(
        f"Expected {NUM_CLASSES} classes, "
        f"but found {train_generator.num_classes}"
    )


class_labels = train_generator.classes
class_indices = train_generator.class_indices


class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(class_labels),
    y=class_labels
)


class_weights = dict(
    zip(
        np.unique(class_labels),
        class_weights_array
    )
)


print("\nClass weights:")

for class_name, class_index in class_indices.items():
    print(
        f"{class_name}: "
        f"{class_weights[class_index]:.4f}"
    )


print("\nLoading MobileNetV2...")


base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)


for layer in base_model.layers:
    layer.trainable = False


for layer in base_model.layers[-20:]:
    layer.trainable = True


print(
    "\nMobileNetV2 total layers:",
    len(base_model.layers)
)

print(
    "Trainable layers:",
    sum(
        layer.trainable
        for layer in base_model.layers
    )
)


model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(
        128,
        activation="relu"
    ),
    layers.BatchNormalization(),
    layers.Dropout(0.4),
    layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )
])


model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00005
    ),
    loss="categorical_crossentropy",
    metrics=[
        tf.keras.metrics.CategoricalAccuracy(
            name="accuracy"
        )
    ]
)


print("\nModel Summary:\n")
model.summary()


early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=4,
    min_delta=0.001,
    restore_best_weights=True,
    verbose=1
)


model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
    model_path,
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)


reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.2,
    patience=2,
    min_lr=1e-7,
    verbose=1
)


print("\n========================================")
print("Starting 5-Class Banana Classification Training")
print("========================================\n")


history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=valid_generator,
    class_weight=class_weights,
    callbacks=[
        early_stopping,
        model_checkpoint,
        reduce_lr
    ]
)


print("\nLoading best saved model...")


best_model = tf.keras.models.load_model(
    model_path
)


print("\n========================================")
print("Validation Performance")
print("========================================")


val_loss, val_accuracy = best_model.evaluate(
    valid_generator,
    verbose=1
)


print(
    f"\nValidation Loss     : {val_loss:.4f}"
)

print(
    f"Validation Accuracy : {val_accuracy * 100:.2f}%"
)


plt.figure(figsize=(10, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title(
    "Training and Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()

plt.savefig(
    "training_validation_accuracy.png",
    dpi=300
)

plt.close()


plt.figure(figsize=(10, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title(
    "Training and Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()

plt.savefig(
    "training_validation_loss.png",
    dpi=300
)

plt.close()


print("\n========================================")
print("Training Completed Successfully!")
print("========================================")


print("\nBest model saved as:")
print(model_path)


print("\nGenerated files:")
print("- banana_ripeness_model.keras")
print("- training_validation_accuracy.png")
print("- training_validation_loss.png")


print("\nClasses:")

for class_name, class_index in class_indices.items():
    print(
        f"{class_index} -> {class_name}"
    )


print("\nIMPORTANT:")

print(
    "The TEST dataset was NOT used during training."
)

print(
    "Use evaluate.py to evaluate the final model on TEST data."
)