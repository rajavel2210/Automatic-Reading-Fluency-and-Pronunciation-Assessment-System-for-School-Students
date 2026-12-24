# Automatic Reading Fluency and Pronunciation Assessment System

A web app that records a student reading a passage and reports accuracy,
reading speed, pauses, repetitions and pronunciation feedback.

## Features

- Passages for classes 1 to 5, or type your own
- Colour-marked words and separate feedback for each skill
- Password-protected teacher dashboard with the last 15 results

## Run on your computer

Needs Python 3.10 or newer. In this folder:

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

To open the dashboard, create `.streamlit/secrets.toml` containing:

    teacher_password = "your-password"

Do not upload this file to GitHub.

The first check downloads the speech models (over 1 GB), so it needs internet.

## Limitations

- English only
- Pronunciation results are estimates and can be affected by accent or noise
- The speech model may mis-hear names or correct small mistakes by itself
- Expression is not measured
- Use digit-free passages (write "five", not "5")

## Privacy

Get consent before recording. Use student codes instead of names online.
