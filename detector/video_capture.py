import cv2

# Use your traffic video path
video_path = r"C:\Users\ujaneshwar s u\videos\triffic.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Cannot open video")
    exit()

while True:

    ret, frame = cap.read()

    if not ret:
        print("Video Ended")
        break

    cv2.imshow("Traffic Video", frame)

    if cv2.waitKey(25) == 27:
        break

cap.release()
cv2.destroyAllWindows()