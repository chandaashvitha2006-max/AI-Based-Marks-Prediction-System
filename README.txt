AI BASED MARKS PREDICTION SYSTEM
=================================

1. Prerequisites
   - Windows PC with Python 3.10+ installed (check "Add Python to PATH" during install).
   - Visual Studio Code.

2. How to Run in VS Code
   - Open the project folder in VS Code.
   - Open Terminal (Ctrl + `) and run:
       .\setup.bat
     (Or double-click setup.bat in File Explorer.)

3. Files Included
   - app.py           : Flask web server and prediction UI.
   - train_model.py   : Generates/uses student_marks.csv and trains RandomForestRegressor.
   - requirements.txt : Python dependencies.
   - setup.bat        : Automates venv setup, install, training, and app launch.
   - README.txt       : Project instructions.

4. Optional Custom Dataset
   - Place your own CSV named student_marks.csv in the root folder with columns:
     study_hours,attendance,previous_marks,sleep_hours,assignments_done,final_marks
   - Re-run: python train_model.py

5. Access URL
   - http://127.0.0.1:5000