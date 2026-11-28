def store_new_student():
    #uses haar cascade classifier to detect faces and store them, creating a database
    import cv2 #for camera and object detection
    import os #to use folders and store

    # Ask student name to create a new person folder
    student_name = input("Enter student name: ")
    folder = f"Students/dataset/{student_name}"
    os.makedirs(folder, exist_ok=True)

    video = cv2.VideoCapture(0)
    facedetect = cv2.CascadeClassifier('data/haarcascade_frontalface_default.xml')

    count = 0
    frame_count = 0
    MAX_IMAGES = 30

    while True:

        ret, frame = video.read()
        #if ret false (if no frame was captured)
        if not ret:
            print("Error reading webcam.")
            break #loop
        """
        (1) gray: frame at grayscale instead of BGR (from cv2.cvtColor())
        cv2.cvtColor() is an openCV mehod to change color format of an image 
            cvt2.cvtColor( source, conversion_code )
                source: original image we want to convert (the frame numpy array captured by video.read() )
                conversion_code: type of color converstion (BGR, the color format webcams usually use, to Grayscale; a cv2 variable)
        (2) faces: coordinates in current iteration frame of detected face (from detectMultiScale())
        facedetect is, as seen above, the variable where the pre-trained classifier is stored.
            .detectMultiscale( image, scaleFactor, minNeighbors, minSize, mazSize ) [in our code we only use three]
                detects objects (in this case, faces) at multiple scales; meaning, close or far from the camera
            gray, the grayscale frame at current iteration, is the image;
            1.3 is the scaleFactor. It reduces the image by a % to increase the chance of matching with the model.
                min: 1.05 reduces size by 5%: algorithm is slower but more thorough
                max: 1.4 reduces size by 40%: algorithm is really fast, but less accuracy, potentially missing faces altogether
            5 is the minNeighbors. The min amount of detection results to agree before considering a face was detected
                between 3(more detection, potentially false positives) and 6(stricter more accurate detections) is a good value
        """
        # the img at current iteration is only set to gray to detect the face and crop it
        # because the haar cascade classifier works with grayscale input
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) 
        faces = facedetect.detectMultiScale(gray, 1.3, 5)


        # Only collect images if exactly one face is detected (as there may be two people in the frame)
        if len(faces) == 1:
            horizontal, vertical, width, height = faces[0] #coordinates of the face, set each to a variable
            cropped_img = frame[vertical:vertical+height, horizontal:horizontal+width]
            frame_count += 1
            print(f"\n{cropped_img}")

            # Save one image every 5 frames
            if frame_count % 5 == 0 and count < MAX_IMAGES:
                count += 1
                image_path = f"{folder}/{student_name}_{count}.jpg"
                cv2.imwrite(image_path, cropped_img)
            cv2.rectangle(frame,(horizontal, vertical), (horizontal+width, vertical+height),(50, 50, 255),2)

        cv2.putText(frame, f"Images collected: {count}/{MAX_IMAGES}",(20, 40), cv2.FONT_HERSHEY_COMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Face Dataset Collection", frame)
        k = cv2.waitKey(1)
        if k == ord('q') or count >= MAX_IMAGES:
            break

    video.release()
    cv2.destroyAllWindows()
    print(f"Dataset collection completed for {student_name}!")