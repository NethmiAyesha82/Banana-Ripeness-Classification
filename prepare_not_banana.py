import os
import random
import shutil

source_dir = r"C:\Users\nethm\Downloads\Natural Images\data\natural_images"

dataset_dir = r"D:\My Projects\Banana Ripeness Project\Banana Ripeness Classification Dataset"

classes = [
    "airplane",
    "car",
    "cat",
    "dog",
    "flower",
    "fruit",
    "motorbike",
    "person"
]

images_per_class = 100

random.seed(42)

train_dir = os.path.join(dataset_dir, "train", "not_banana")
valid_dir = os.path.join(dataset_dir, "valid", "not_banana")
test_dir = os.path.join(dataset_dir, "test", "not_banana")

os.makedirs(train_dir, exist_ok=True)
os.makedirs(valid_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

for class_name in classes:

    class_dir = os.path.join(source_dir, class_name)

    if not os.path.exists(class_dir):
        print(f"Folder not found: {class_name}")
        continue

    images = [
        file for file in os.listdir(class_dir)
        if file.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    random.shuffle(images)

    selected_images = images[:images_per_class]

    train_images = selected_images[:70]
    valid_images = selected_images[70:85]
    test_images = selected_images[85:100]

    for image in train_images:
        source = os.path.join(class_dir, image)
        destination = os.path.join(
            train_dir,
            f"{class_name}_{image}"
        )
        shutil.copy2(source, destination)

    for image in valid_images:
        source = os.path.join(class_dir, image)
        destination = os.path.join(
            valid_dir,
            f"{class_name}_{image}"
        )
        shutil.copy2(source, destination)

    for image in test_images:
        source = os.path.join(class_dir, image)
        destination = os.path.join(
            test_dir,
            f"{class_name}_{image}"
        )
        shutil.copy2(source, destination)

    print(f"{class_name}: 100 images copied")

print()
print("Not-banana dataset preparation completed.")
print("Train images:", len(os.listdir(train_dir)))
print("Valid images:", len(os.listdir(valid_dir)))
print("Test images:", len(os.listdir(test_dir)))