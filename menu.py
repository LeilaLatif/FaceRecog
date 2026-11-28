import new_student as st
import os

while True:
    print("\n******************** MENU ******************** \n   *** 1) View students attendance \n   *** 2) Add new student \n   *** 3) Record student attendance\n   *** 4)Exit program")
    choice = input(" - ").strip().lower()

    if choice == "1" or choice== "one":
        student_names = os.listdir("Students/dataset")
        print("Student's list:")
        for i in range(len(student_names)):
            #for student in student_names:
                print(f"   - {i+1}. {student_names[i].title()}")
        
    elif choice == "2" or choice == "two":
        print("****************Adding new student****************")
        st.store_new_student()

    elif choice == "3" or choice == "three":
         print("")

    elif choice == "4" or choice =="four":
         print("\nThank you for visiting.")
         break

    else:
        print("\nError. Please input any of the options below (1-3).")

print("End of program")