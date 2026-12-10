# Pasigarbo Attendance Analytics Dashboard

A Streamlit dashboard for analyzing actual Google Forms responses about student attendance at Pasigarbo.

## Important: use your actual responses
The dashboard now includes a **CSV/Excel upload** in the left sidebar. Export your Google Forms responses as CSV or Excel, then upload that file. The dashboard analyzes the uploaded file during that session. The uploaded data is not automatically added to this GitHub repository.

A small synthetic sample dataset is included only so you can test the dashboard before uploading actual responses. It is not real ADSSU data and must not be used as research findings.

## Expected columns
The app tries to recognize common Google Forms question wording. For the most reliable setup, use these column names (you can rename the header row in a copy of your export):

- `Year_Level`
- `Department`
- `Attended_Pasigarbo` (values Yes/No)
- `Interest_Rating`
- `Announcement_Awareness`
- `Class_Schedule_Factor`
- `Free_Time_Factor`
- `Transportation_Factor`
- `Budget_Factor`
- `Peer_Encouragement`

Optional columns:
- `Attendance_Frequency`
- `Main_Reason_for_Not_Attending`

The seven rating fields should contain numeric values (for example, 1 to 5). If your Google Forms export uses different question wording, edit the `ALIASES` dictionary near the top of `app.py` and add your exact column heading as an alias for the matching field.

## Model and target
The target is the respondent's reported attendance (`Attended_Pasigarbo`). The Decision Tree uses year level, department, and the seven rating fields. It intentionally excludes attendance frequency and reason for not attending because those fields are only asked conditionally and can reveal the target (data leakage).

Model results are calculated from a held-out test split of the uploaded data. They are preliminary and depend on response count, class balance, data quality, and survey design. Do not claim strong predictive performance based on a small sample.

## Run locally
1. Install Python.
2. Extract this ZIP.
3. Open a terminal in the extracted folder.
4. Install packages:

   `pip install -r requirements.txt`

5. Start the app:

   `streamlit run app.py`

6. In the browser, use the left sidebar to upload your actual Google Forms CSV or Excel file.

## Deploy with GitHub and Streamlit Community Cloud
1. Create a GitHub repository.
2. Upload all files and folders from this ZIP.
3. In Streamlit Community Cloud, connect the repository.
4. Set the main file path to `app.py`.
5. Deploy.
6. Open the dashboard URL and upload your actual CSV/XLSX responses.

## Privacy
Remove names, email addresses, student numbers, and other direct identifiers before uploading or sharing the dataset. Keep the original response file in a secure location and share only anonymized data with people who are authorized to access it.
