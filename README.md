# 🏠 House Price Prediction System (ML + Full Stack)

An end-to-end Machine Learning project that predicts house prices based on key features like area, number of rooms, and amenities, with a real-time interactive web interface.

---

## 🚀 Features

* 📊 Machine Learning model using Random Forest
* ⚡ FastAPI backend for real-time predictions
* 🌐 Modern frontend built with Next.js & Tailwind CSS
* 📈 Data visualization (Heatmap, Scatter Plot, Residual Analysis)
* 💾 Model persistence using Joblib
* 🔄 End-to-end pipeline (Data → Model → API → UI)

---

## 🧠 Model Details

| Metric   | Value  |
| -------- | ------ |
| RMSE     | ~1.35M |
| MAE      | ~896K  |
| R² Score | ~0.61  |

✔ Indicates a reasonably accurate regression model for real-world housing data.

---

## 📊 Visualizations

### 🔹 Feature Correlation Heatmap

![Heatmap](images/heatmap.png)

### 🔹 Actual vs Predicted Prices

![Prediction](outputs/prediction_clean.png)

### 🔹 Scatter Plot (Model Fit)

![Scatter](outputs/prediction_scatter.png)

### 🔹 Residual Plot (Error Analysis)

![Residual](outputs/residual.png)

---

## 🛠️ Tech Stack

* **Backend:** Python, FastAPI
* **ML:** Scikit-learn, Pandas, NumPy
* **Frontend:** Next.js, React, Tailwind CSS
* **Visualization:** Matplotlib, Seaborn

---

## ⚙️ Installation & Setup

### 1️⃣ Clone Repository

```bash
git clone https://github.com/khadergous12-stack/House-Price-Prediction.git
cd House-Price-Prediction
```

---

### 2️⃣ Install Backend Dependencies

```bash
pip install -r requirements.txt
```

---

### 3️⃣ Train Model

```bash
python main.py
```

---

### 4️⃣ Run Backend API

```bash
uvicorn serving.app:app --reload
```

---

### 5️⃣ Run Frontend

```bash
cd frontend
npm install
npm run dev
```

---

## 💡 Example Input

* Area: 5000 sq.ft
* Bedrooms: 3
* Bathrooms: 2
* Stories: 2
* Parking: 1
* Air Conditioning: Yes
* Preferred Area: Yes

---

## 📌 Key Learnings

* Feature engineering significantly improves model performance
* Residual plots help detect model bias and errors
* Full-stack integration of ML models enables real-world deployment

---

## 🙏 Acknowledgement

Special thanks to **Umesh Yadav Sir** for guidance and support.

---

## 👨‍💻 Author

**Khader Gouse**

---

## ⭐ If you like this project

Give it a ⭐ on GitHub and feel free to fork it!
