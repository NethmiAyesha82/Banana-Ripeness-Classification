import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


dataset_dir = r"D:\My Projects\Banana Ripeness Project\Banana Ripeness Classification Dataset"

test_dir = os.path.join(dataset_dir, "test")

model_path = os.path.join(
    dataset_dir,
    "banana_ripeness_model.keras"
)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_CLASSES = 5


if not os.path.exists(test_dir):
    raise FileNotFoundError(
        f"Test folder not found: {test_dir}"
    )


if not os.path.exists(model_path):
    raise FileNotFoundError(
        f"Model not found: {model_path}"
    )


test_datagen = ImageDataGenerator(
    preprocessing_function=
    tf.keras.applications.mobilenet_v2.preprocess_input
)


test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)


print("\nTest Class Indices:")
print(test_generator.class_indices)


if test_generator.num_classes != NUM_CLASSES:
    raise ValueError(
        f"Expected {NUM_CLASSES} classes, "
        f"but found {test_generator.num_classes}"
    )


model = tf.keras.models.load_model(
    model_path
)


print("\n========================================")
print("Testing 5-Class Banana Classification Model")
print("========================================")


test_loss, test_accuracy = model.evaluate(
    test_generator,
    verbose=1
)


print(
    f"\nTest Loss     : {test_loss:.4f}"
)

print(
    f"Test Accuracy : {test_accuracy * 100:.2f}%"
)


predictions = model.predict(
    test_generator,
    verbose=1
)


y_pred = np.argmax(
    predictions,
    axis=1
)


y_true = test_generator.classes


class_names = list(
    test_generator.class_indices.keys()
)


print("\n========================================")
print("Classification Report")
print("========================================\n")


report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    digits=4
)


print(report)


cm = confusion_matrix(
    y_true,
    y_pred
)


print("\n========================================")
print("Confusion Matrix")
print("========================================")

print(cm)


disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)


fig, ax = plt.subplots(
    figsize=(9, 9)
)


disp.plot(
    ax=ax,
    xticks_rotation=45
)


plt.title(
    "Banana Ripeness Classification Confusion Matrix"
)


plt.tight_layout()


plt.savefig(
    "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close()


print("\n========================================")
print("Evaluation Completed Successfully!")
print("========================================")


print("\nGenerated file:")
print("- confusion_matrix.png")


print("\nClasses:")

for index, class_name in enumerate(class_names):
    print(
        f"{index} -> {class_name}"
    )