import cv2
import datetime
import numpy as np
import pytesseract

# Use German language for OCR
tess_lang = 'deu'

# Initialize camera
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

if not cap.isOpened():
    print("Cannot open camera")
    exit()

# Warm up camera
for _ in range(30):
    cap.read()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    cv2.imshow('Camera', frame)
    key = cv2.waitKey(1)

    if key == ord('q'):
        break
    elif key == ord('s'):
        # Sharpen image
#        sharpened = cv2.filter2D(frame, -1, np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]))

        # Save image
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"photo_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        print(f"[INFO] Saved: {filename}")

        # Convert image to grayscale for better OCR results
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # OCR using pytesseract (German language)
        text = pytesseract.image_to_string(gray, lang=tess_lang)

        print(f"\n[OCR TEXT from {filename}]:\n{text.strip()}\n")

cap.release()
cv2.destroyAllWindows()

