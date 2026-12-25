---
title: Student Early Dropout Warning System
emoji: 🎓
colorFrom: blue
colorTo: indigo
sdk: streamlit
app_file: app.py
pinned: false
---

# Student Early Dropout Warning System

The Gradio app estimates a student's dropout risk using the UCI Academic
Success dataset. It uses the seven key features shown in the app and fills
other feature values with their dataset medians.

## Run and get a temporary live link

```bash
pip install -r requirements.txt
python app.py
```

Gradio prints a temporary public `gradio.live` link. Keep the process running
while people use the link.

## Keep the app online with Hugging Face Spaces

1. Create a new **Gradio** Space at [huggingface.co/new-space](https://huggingface.co/new-space).
2. Upload `app.py` and `requirements.txt` to the Space (or push them to its Git repository).
3. The Space builds the app and gives you a persistent public URL.

The app fetches the dataset and trains the model on startup. It uses the
same risk thresholds as the notebook: below 40% is low risk, 40–70% is
medium risk, and 70% or higher is high risk.
