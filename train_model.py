import cv2
import os
import numpy as np

dataset_path = "dataset/Mallikarjun"

faces = []
labels = []

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

print("Training started...")

for image_name in os.listdir(dataset_path):
    image_path = os.path.join(dataset_path, image_name)
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    faces.append(img)
    labels.append(0)  # Only one person, so label = 0

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(labels))

recognizer.save("trainer.yml")

print("Training completed and model saved as trainer.yml")