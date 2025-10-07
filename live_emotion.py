import cv2
import numpy as np
from tensorflow.keras.models import load_model

# --- Load the Trained Model and Face Detector ---
# Load the model we trained in the previous step
model = load_model('emotion_model.h5')

# Load the Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# --- Define Emotion Labels ---
# Make sure this list is in the same order as the training folders
# Check the output of `train_classifier.py` for the correct order
EMOTION_LABELS = ['angry', 'disgusted', 'fearful', 'happy', 'neutral', 'sad', 'surprised']
# Note: You might need to adjust this order based on your dataset folders.
# Alphabetical order is a common default.

# --- Webcam Feed Processing ---
cap = cv2.VideoCapture(0) # 0 is the default camera

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert frame to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the frame
    faces = face_cascade.detectMultiScale(
        gray, 
        scaleFactor=1.1, 
        minNeighbors=5, 
        minSize=(30, 30)
    )

    # Process each detected face
    for (x, y, w, h) in faces:
        # Extract the face region (Region of Interest - ROI)
        roi_gray = gray[y:y+h, x:x+w]
        
        # --- Preprocess the face for the model ---
        # 1. Resize to 48x48
        roi_gray = cv2.resize(roi_gray, (48, 48), interpolation=cv2.INTER_AREA)
        # 2. Convert to a format the model expects
        face_pixels = roi_gray.astype('float32') / 255.0 # Normalize
        face_pixels = np.expand_dims(face_pixels, axis=0) # Add batch dimension
        face_pixels = np.expand_dims(face_pixels, axis=-1) # Add color channel dimension

        # --- Make a Prediction ---
        prediction = model.predict(face_pixels)
        
        # Get the emotion with the highest probability
        max_index = np.argmax(prediction[0])
        predicted_emotion = EMOTION_LABELS[max_index]

        # --- Display the Result ---
        # Draw a rectangle around the face
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        # Put the emotion text above the rectangle
        cv2.putText(frame, predicted_emotion, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    # Display the final frame
    cv2.imshow('Emotion Detector', frame)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- Cleanup ---
cap.release()
cv2.destroyAllWindows()