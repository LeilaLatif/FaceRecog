import cv2
import numpy as np

video = cv2.VideoCapture(0) #0 means default camera. Ex 1 or 2 can be USB camera
if not video.isOpened(): #validation of camera opening or not
    print("Error: Could not open webcam.")
    exit()

#pretrained model for detecting faces
facedetect = cv2.CascadeClassifier('data/haarcascade_frontalface_default.xml')

faces_data = []
i = 0

while True:
    """
    read() returns 2 values, boolean and numpy array (image from the webcam)
    ret = boolean(ex: true/false if it failed) 
    frame = numpy array of pixels(ex: frame:
    frame =
    [
    [[12,45,200], [33,88,100], ...],
    [[200,100,55], [44,66,77], ...],
    ...
    ]
    """
    ret, frame = video.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = facedetect.detectMultiScale(gray, 1.3, 5)
    for (x, y, w, h) in faces:
        crop_img = frame[y:y+h, x:x+w, :]
        resized_img = cv2.resize(crop_img, (50, 50))
        if len(faces_data) <= 100 and i % 10 == 0:
            faces_data.append(resized_img)
        i = i + 1
        cv2.putText(frame, str(len(faces_data)), (50, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (50, 50, 255), 1)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (50, 50, 255), 1)
    cv2.imshow("Frame", frame)
    k = cv2.waitKey(1)

    print(f"face: {faces_data} \n supposed frames: {i}")
    print(frame.shape)

    if k == ord('q'):
        break

video.release()
cv2.destroyAllWindows()