# 🌿 Plant Disease Detection Using Deep Learning

An AI-powered plant disease classification application built using **Convolutional Neural Networks (CNN), EfficientNetB0, TensorFlow, and Streamlit**. The application predicts plant diseases from leaf images and provides visual explanations using Grad-CAM.

## 🌐 Live Application

[Click here to try Plant Disease Detection](https://plantdiseasedetection-icotsj8yrcaalqmstbpvmg.streamlit.app/)

## 📌 Project Overview

Plant diseases can negatively affect crop quality and agricultural productivity. Identifying diseases manually can be time-consuming and requires agricultural expertise.

This project uses deep learning and image classification to identify plant diseases from leaf images. Users can upload a leaf image and receive a predicted disease category, confidence score, Grad-CAM visualization, and general recommendations.

## 🎯 Objectives

- Develop a deep learning model for plant disease classification.
- Compare a custom CNN with EfficientNetB0.
- Apply transfer learning to improve classification performance.
- Evaluate model performance using appropriate classification metrics.
- Use Grad-CAM to visualize image regions influencing predictions.
- Deploy an interactive application using Streamlit.

## 📂 Dataset

The project uses the PlantVillage dataset.

The dataset contains images of healthy and diseased plant leaves across 15 selected classes.

The images are organized into training, validation, and testing datasets for model development and evaluation.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | TensorFlow, Keras |
| Models | CNN, EfficientNetB0 |
| Image Processing | Pillow |
| Data Visualization | Matplotlib |
| Model Explainability | Grad-CAM |
| Web Application | Streamlit |
| Version Control | Git, GitHub |
| Deployment | Streamlit Community Cloud |

## 🧠 Methodology

1. **Data Preparation:** Load, organize, and preprocess the plant leaf images.
2. **Image Augmentation:** Apply image augmentation to improve training diversity.
3. **CNN Development:** Build and train a custom convolutional neural network.
4. **Transfer Learning:** Use the EfficientNetB0 architecture for feature extraction and fine-tuning.
5. **Model Evaluation:** Evaluate the models using test accuracy, precision, recall, F1-score, and a confusion matrix.
6. **Explainable AI:** Apply Grad-CAM to visualize regions contributing to the prediction.
7. **Deployment:** Integrate the trained model into a Streamlit application.

## 📊 Model Performance

**EfficientNetB0 Test Results**

| Metric | Result |
|---|---:|
| Validation Accuracy | 97.03% |
| Test Accuracy | 95.35% |
| Test Loss | 0.1454 |
| Number of Classes | 15 |
| Test Images | 3,096 |

The classification report also includes class-wise precision, recall, and F1-score.

## 🔍 Grad-CAM Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) provides a visual explanation of the model's predictions by highlighting image regions that contributed to the selected class.

This helps users understand which areas influenced the model's classification.

## 🚀 Application Features

- Upload plant leaf images.
- Predict the plant disease or healthy category.
- Display prediction confidence.
- Generate Grad-CAM visualizations.
- Display general recommendations based on the prediction.
- Interactive and user-friendly Streamlit interface.

## 💻 Run the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/pravalikabarepu/plant_disease_detection.git
cd plant_disease_detection
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the application

```bash
streamlit run app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

## 📁 Project Structure

```text
plant_disease_detection/
│
├── app.py
├── requirements.txt
├── .gitignore
├── models/
│   └── plant_disease_efficientnet.keras
│
├── dataset/
├── outputs/
└── notebooks/
```

*Note: The dataset folder is excluded from GitHub. The structure above is a simplified overview; adjust folder names to match the actual repository.*

## 🔮 Future Enhancements

- Expand the dataset with more plant species and disease categories.
- Improve model generalization using real-world field images.
- Explore lightweight architectures for mobile deployment.
- Add multilingual support for farmers.
- Improve recommendations with agricultural domain knowledge.

## 👩‍💻 Author

**Pravalika Barepu**

- GitHub: [pravalikabarepu](https://github.com/pravalikabarepu)
- Project Repository: [Plant Disease Detection](https://github.com/pravalikabarepu/plant_disease_detection)
- Live Application: [Plant Disease Detection](https://plantdiseasedetection-icotsj8yrcaalqmstbpvmg.streamlit.app/)

---

*This project demonstrates an end-to-end deep learning workflow, from image preprocessing and model development to explainability and cloud deployment.*
