# Student Performance Prediction System

A small, beginner-friendly machine-learning project built with Python, Pandas,
Scikit-learn, and Streamlit. The web app takes study and school information and
estimates an exam score from a sample dataset.

> **Learning demo:** `data/student_scores.csv` contains invented sample records.
> This model is not validated for real students and must not be used for grading,
> admissions, or other important decisions.

## Project files

```text
Student-Performance-Prediction/
├── app.py                       # Streamlit interface and model training
├── data/
│   └── student_scores.csv       # Small sample dataset
├── requirements.txt             # Python package dependencies
└── README.md                    # Setup and usage guide
```

## What each part does

1. **Load the data:** Pandas reads `data/student_scores.csv` into a table.
2. **Choose inputs and outcome:** The five student-information columns are the
   model inputs; `exam_score` is the value the model learns to estimate.
3. **Check the data:** The app checks for required columns, blank values, and
   enough records to make a train/test split.
4. **Train and evaluate:** Scikit-learn splits the sample data into training and
   test portions. A Random Forest regressor learns from the training records,
   then its predictions on the held-out records are used to calculate mean
   absolute error and R².
5. **Train the final model:** A fresh Random Forest is trained on all sample
   records for the predictions shown in the app.
6. **Use the dashboard:** Enter study hours, attendance, previous marks,
   assignment score, and sleep hours, then select **Predict exam score**. The
   dashboard shows the estimated score, input charts, and evaluation metrics.
   Expand **How does the prediction work?** in the app for a short explanation.
   The model is cached while the app runs.

The CSV columns are study hours per day, attendance percentage, previous exam
score, assignment completion percentage, sleep hours per night, and exam score.
The app labels the assignment-completion input as an assignment score. Scores
and percentages use a 0–100 scale.

## Run it in VS Code (Windows)

1. Install Python 3.10 or later and install **Python** (Microsoft) and
   **Pylance** in VS Code.
2. In VS Code, choose **File → Open Folder...** and open this project folder.
3. Open **Terminal → New Terminal**. Create a project-specific environment:

   ```powershell
   py -m venv .venv
   ```

4. Select that environment in VS Code: press **Ctrl+Shift+P**, choose
   **Python: Select Interpreter**, and select the interpreter inside `.venv`.
5. Activate it in the terminal:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, use the virtual-environment Python directly
   in the next commands instead: `.venv\Scripts\python.exe`.
6. Install the project packages:

   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

7. Start the app:

   ```powershell
   python -m streamlit run app.py
   ```

8. Streamlit opens the app in your browser. If it does not, copy the
   `Local URL` shown in the terminal (usually `http://localhost:8501`) into
   your browser. To stop the app, focus the terminal and press **Ctrl+C**.

If you did not activate `.venv`, replace `python` in steps 6 and 7 with
`.venv\Scripts\python.exe`.

## Try a prediction

Enter values for daily study hours, attendance, previous marks, assignment
score, and nightly sleep. Click **Predict exam score** to display the estimate
and charts of the submitted inputs. The result is a model estimate, not a
promise of an actual exam result.

## Use your own data

Replace the sample CSV while keeping the same six column names and numeric
formats. Include at least eight complete student records. After changing the
CSV, use the Streamlit menu to clear the app cache or restart the app so the
model is trained again.
