import cv2
import os
import torch
import torch.nn as nn
from torchvision import transforms
from pygame import mixer
import sys

# --- Corrected PyTorch Model Definition (must match the trained model) ---
class DrowsinessNet(nn.Module):
    def __init__(self):
        super(DrowsinessNet, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Dropout(0.25)
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

def check_file_exists(path, error_message):
    if not os.path.exists(path):
        print(f"Error: {error_message} not found at '{path}'")
        sys.exit(1)

# --- Main Application ---
# Initialize sound mixer
mixer.init()
alarm_sound_path = 'alarm.wav'
check_file_exists(alarm_sound_path, "Alarm sound file")
sound = mixer.Sound(alarm_sound_path)

# Use OpenCV's built-in Haar cascade path
haar_cascade_dir = cv2.data.haarcascades
face_cascade_path = os.path.join(haar_cascade_dir, 'haarcascade_frontalface_alt.xml')
leye_cascade_path = os.path.join(haar_cascade_dir, 'haarcascade_lefteye_2splits.xml')
reye_cascade_path = os.path.join(haar_cascade_dir, 'haarcascade_righteye_2splits.xml')

# Check for cascade files
check_file_exists(face_cascade_path, "Face cascade XML")
check_file_exists(leye_cascade_path, "Left eye cascade XML")
check_file_exists(reye_cascade_path, "Right eye cascade XML")

face = cv2.CascadeClassifier(face_cascade_path)
leye = cv2.CascadeClassifier(leye_cascade_path)
reye = cv2.CascadeClassifier(reye_cascade_path)

# Load the PyTorch model
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = DrowsinessNet()
model_path = 'models/pytorch_cnn_drowsiness.pth'
check_file_exists(model_path, "Trained model file")
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval() # Set model to evaluation mode

# Define image transformation for prediction (now includes Resize)
preprocess = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((24, 24), antialias=True),
    transforms.Normalize([0.5], [0.5])
])

def predict_eye(eye_img):
    # The input eye_img is a numpy array (ROI from opencv)
    # The resize operation is now handled by the preprocess pipeline
    eye_img_tensor = preprocess(eye_img).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(eye_img_tensor)
        _, prediction = torch.max(outputs, 1)
    # Class 0 is 'Closed', Class 1 is 'Open'
    return prediction.item()

# --- Main Loop ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    sys.exit(1)

font = cv2.FONT_HERSHEY_COMPLEX_SMALL
score = 0
thicc = 2

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces in the frame
    faces = face.detectMultiScale(gray, minNeighbors=5, scaleFactor=1.1, minSize=(25, 25))
    
    drowsy_in_frame = False

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (100, 100, 100), 1)
        
        # Create Region of Interest (ROI) for the face
        roi_gray = gray[y:y+h, x:x+w]

        # Detect eyes within the face ROI
        left_eye = leye.detectMultiScale(roi_gray)
        right_eye = reye.detectMultiScale(roi_gray)
        
        # Default to open if eyes not found
        lpred = 1 
        rpred = 1

        if len(left_eye) > 0:
            (ex, ey, ew, eh) = left_eye[0]
            l_eye_roi = roi_gray[ey:ey+eh, ex:ex+ew]
            lpred = predict_eye(l_eye_roi)

        if len(right_eye) > 0:
            (ex, ey, ew, eh) = right_eye[0]
            r_eye_roi = roi_gray[ey:ey+eh, ex:ex+ew]
            rpred = predict_eye(r_eye_roi)
            
        # If both eyes are closed (prediction is 0)
        if rpred == 0 and lpred == 0:
            drowsy_in_frame = True
        
        # Process only the first detected face
        break

    # Update score based on the frame's drowsiness state
    if drowsy_in_frame:
        score += 1
        cv2.putText(frame, "Closed", (10, height - 20), font, 1, (255, 255, 255), 1, cv2.LINE_AA)
    else:
        score -= 1
        cv2.putText(frame, "Open", (10, height - 20), font, 1, (255, 255, 255), 1, cv2.LINE_AA)

    if score < 0:
        score = 0
    
    cv2.putText(frame, 'Score:' + str(score), (100, height - 20), font, 1, (255, 255, 255), 1, cv2.LINE_AA)
    
    if score > 15: # Drowsiness threshold
        try:
            sound.play()
        except:
            pass
        
        # Visual alarm: flashing red border
        if thicc < 16:
            thicc += 2
        else:
            thicc -= 2
            if thicc < 2:
                thicc = 2
        cv2.rectangle(frame, (0, 0), (width, height), (0, 0, 255), thicc)

    cv2.imshow('Drowsiness Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()