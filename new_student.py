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
        """
        video.read() returns two values
            stored in ret - boolean (if image was successfully read)
            stored in frame - the numpy array of the image
        """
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

            """
            cv2.imwrite(output file name including extension ("output.png", image array to save)
            cv2.rectangle(image, start_point, end_point, color, thickness)
                image: input image where the rectangle will be drawn.
                start_point: Tuple (x, y) for the top-left corner of the rectangle.
                end_point: Tuple (x, y) for the bottom-right corner of the rectangle.
                color: Rectangle border color in BGR format (e.g., (255, 0, 0) for blue).
                thickness: Thickness of rectangle border in pixels. Use -1 to fill the rectangle with color.
            """
            # Save one image every 5 frames
            # every multiplier of 5 divided by 5 = remainder 0. so at 5, 10, 15, 20, etc. its true
            if frame_count % 5 == 0 and count < MAX_IMAGES:
                count += 1 
                image_path = f"{folder}/{student_name}_{count}.jpg"  #Student/dataset/Leila_1 until _30
                cv2.imwrite(image_path, cropped_img)
            cv2.rectangle(frame,(horizontal, vertical), (horizontal+width, vertical+height),(50, 50, 255),2)

        """
        cv.putText(image for putting text, text, coodinates to place text, letter font, letter size, letter color, letter thickness)
        cv.imshow(window title, image to display)
        cv.waitKey(time in miliseconds to wait)
            it updates the opencv window every 1 milisec
            checks for a key event (if key was pressed)
        ord('q') converts a character into as ASCII number
        """
        cv2.putText(frame, f"Images collected: {count}/{MAX_IMAGES}",(20, 40), cv2.FONT_HERSHEY_COMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Face Dataset Collection", frame) #with this the window shows up
        k = cv2.waitKey(1) #k stores the ASCII code of the key
        if k == ord('q') or count >= MAX_IMAGES: #and ordd('q') stores ASCII code of 'q', so if its pressed its true
            break

    video.release()
    cv2.destroyAllWindows()
    print(f"Dataset collection completed for {student_name}!")