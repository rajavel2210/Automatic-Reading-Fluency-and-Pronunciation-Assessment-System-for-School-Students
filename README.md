# Reading assessment

Needs Python 3.10 or newer. In this folder:

    pip install -r requirements.txt
    streamlit run app.py

The first check downloads the speech model, so it needs internet once.

Limits: "unclear" comes from the recogniser's confidence, not a phoneme-level
pronunciation test. The recogniser may also correct small mistakes by itself.
Avoid digits in passages (write "five", not "5").
