<div align="center">

# 🎓 AI Student Placement Prediction System

### *Will a student land the offer? Let the model decide.*

A machine learning web app that predicts whether a student is likely to be **Placed** or **Not Placed**, based on academics, work experience, and specialization — powered by a Random Forest Classifier and served through Flask.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0-000000?logo=flask&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

</div>

---

## 💡 The Idea

Every placement season, colleges sift through hundreds of student profiles — academic scores, internships, aptitude, communication skills — trying to gauge who's placement-ready. It's slow, inconsistent, and hard to scale.

This project asks a simple question: **can a model learn the pattern faster and more consistently than a manual review?**

Feed in a student's academic and skill profile, and the model returns a prediction — *Placed* or *Not Placed* — along with a confidence score, in real time, through a clean web interface.

---

## ⚙️ How It Works

```
Student Details  →  Preprocessing  →  Random Forest  →  Placed / Not Placed
   (Flask form)      (encode + scale)    (100 trees)         (+ confidence %)
```

1. **`train_model.py`** reads the dataset, drops `salary` (it's only known *after* placement — including it would leak the answer), label-encodes categorical fields, and trains a `RandomForestClassifier`.
2. Both the trained model **and** the fitted encoders are saved — so the app never has to guess or hardcode what `"Male"` or `"Yes"` map to.
3. **`app.py`** loads those artifacts, serves a form, and returns a live prediction the moment a student submits their details.

---

## 🖥️ Tech Stack

| Layer | Tools |
|---|---|
| **Model** | scikit-learn — Random Forest Classifier |
| **Backend** | Flask |
| **Data handling** | Pandas, NumPy |
| **Frontend** | HTML5, CSS3 |
| **Persistence** | Joblib |

---

## 📂 Project Structure

```
Student_Placement_Project/
│
├── app.py                 # Flask web application
├── train_model.py         # Trains & saves the model + encoders
├── generate_dataset.py    # Builds the training dataset
├── placement.csv          # Training data
├── placement_model.pkl    # Trained model (generated)
├── label_encoders.pkl     # Saved label encoders (generated)
├── requirements.txt
│
├── templates/
│   ├── index.html          # Input form
│   └── result.html         # Prediction result
│
├── static/
│   └── style.css
│
└── README.md
```

---

## 🚀 Getting Started

```bash
# 1. Clone the repo
git clone https://github.com/bondidhanush01-bit/student-placement-prediction.git
cd student-placement-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model (skip if placement_model.pkl is already included)
python train_model.py

# 4. Launch the app
python app.py
```

Then open **http://127.0.0.1:5000** and start predicting. 🎯

---

## 📊 Model Snapshot

| Metric | Score |
|---|---|
| Accuracy | ~83% |
| Algorithm | Random Forest (100 estimators) |
| Train/Test Split | 80 / 20, stratified |

> Swap in the real [Kaggle Campus Placement dataset](https://www.kaggle.com/datasets/benroshan/factors-affecting-campus-placement) and re-run `train_model.py` to benchmark against real-world outcomes — no other code needs to change.

---

## 🧠 What This Project Taught Me

- Why **data leakage** matters (and why `salary` had to go)
- Keeping training-time and inference-time encoding perfectly in sync
- Shipping a model as an actual usable product, not just a notebook metric
- Building a UI that doesn't feel like an afterthought

---

## 🔭 Roadmap

- [ ] Add a `/predict` JSON API for programmatic access
- [ ] Feature-importance chart — *why* did the model predict this?
- [ ] Dockerize + deploy a live demo
- [ ] Client-side form validation
- [ ] CI pipeline (GitHub Actions) for automated testing

---

<div align="center">

**Built as part of my AI/ML learning journey.**
If this project is useful or you have suggestions, a ⭐ or a PR is always welcome!

</div>
