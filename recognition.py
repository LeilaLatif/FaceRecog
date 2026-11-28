#this is all from chatGPT for now
import cv2
import os
import csv
from datetime import datetime
from deepface import DeepFace


def record_attendance():

    dataset_path = "Students/dataset"
    attendance_folder = "Students/attendance"

    if not os.path.isdir(dataset_path) or not os.listdir(dataset_path):
        print("No registered students found!")
        return

    os.makedirs(attendance_folder, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    attendance_file = os.path.join(
        attendance_folder, f"{today}.csv"
    )

    video = cv2.VideoCapture(0)
    if not video.isOpened():
        print("Error opening webcam!")
        return
    print("\n=== ATTENDANCE SYSTEM ===")
    print("Press S to scan faces.")
    print("Press Q to quit.")

    # Keep track of students already recorded in this session
    recorded_students = set()
    # Also load students recorded earlier today
    if os.path.exists(attendance_file):
        with open(attendance_file, "r", newline="") as file:
            reader = csv.DictReader(file)
            for row in reader:
                recorded_students.add(row["Student"])

    while True:
        ret, frame = video.read()
        if not ret:
            print("Error reading webcam.")
            break
        # Display camera
        cv2.imshow("Attendance System", frame)
        key = cv2.waitKey(1) & 0xFF
        # Quit camera
        if key == ord('q'):
            break
        # Scan when S is pressed
        elif key == ord('s'):
            print("\nScanning faces...")
            try:
                # Detect and extract all faces
                faces = DeepFace.extract_faces(
                    img_path=frame,
                    detector_backend="opencv",
                    enforce_detection=False,
                    align=True
                )
                if not faces:
                    print("No faces detected!")
                    continue
                print(f"Detected {len(faces)} face(s).")
                for index, face_data in enumerate(faces):
                    face_img = face_data["face"]
                    # DeepFace.extract_faces returns normalized RGB
                    # values between 0 and 1.
                    face_img = (face_img * 255).astype("uint8")
                    # Convert RGB to BGR for DeepFace.find
                    face_img = cv2.cvtColor(
                        face_img, cv2.COLOR_RGB2BGR
                    )
                    # Ignore very small detected faces
                    if face_img.shape[0] < 50 or face_img.shape[1] < 50:
                        print(f"Face {index + 1}: Too small to recognize.")
                        continue
                    # Compare this individual face against the dataset
                    results = DeepFace.find(
                        img_path=face_img,
                        db_path=dataset_path,
                        model_name="Facenet512",
                        detector_backend="skip",
                        enforce_detection=False,
                        silent=True
                    )
                    # Get the matching results
                    matches = results[0] if len(results) > 0 else None
                    student_name = "Unknown"
                    if matches is not None and not matches.empty:
                        identity_path = matches.iloc[0]["identity"]
                        student_name = os.path.basename(
                            os.path.dirname(identity_path)
                        )
                    # Handle unknown people
                    if student_name == "Unknown":
                        print(f"Face {index + 1}: UNKNOWN PERSON")
                    else:
                        print(f"Face {index + 1}: {student_name}")
                        # Avoid duplicate attendance
                        if student_name not in recorded_students:
                            current_time = datetime.now().strftime("%H:%M:%S")
                            file_exists = os.path.exists(attendance_file)
                            with open(attendance_file, "a", newline="") as file:
                                writer = csv.writer(file)
                                if not file_exists:
                                    writer.writerow([
                                        "Student",
                                        "Date",
                                        "Arrival Time"
                                    ])
                                writer.writerow([
                                    student_name,
                                    today,
                                    current_time
                                ])
                            recorded_students.add(student_name)
                            print(f"  Attendance recorded at {current_time}")
                        else:
                            print("  Already marked present.")
            except Exception as e:
                print(f"Recognition error: {e}")

    video.release()
    cv2.destroyAllWindows()
    print("\nAttendance session ended.")
