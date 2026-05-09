# Buat file test_camera.py untuk cek kamera
import cv2

# Coba buka kamera default
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Kamera tidak terdeteksi!")
else:
    print("Kamera tersedia")
    cap.release()