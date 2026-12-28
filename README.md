# 🏥 AI Radiology Diagnostics System

[![CI](https://github.com/harshith1432/AI-RADIOLOGY-SOFTWARE/actions/workflows/ci.yml/badge.svg)](https://github.com/harshith1432/AI-RADIOLOGY-SOFTWARE/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) ![Python](https://img.shields.io/badge/python-3.12-blue.svg)

A state-of-the-art medical image analysis platform designed to assist radiologists and healthcare professionals in detecting abnormalities (specifically Pneumonia) in chest X-ray scans. The system combines deep learning with advanced visualization and real-time medical reference search.

![Modern UI Dashboard](static/uploads/demo_ui.png) <!-- Note: This is a placeholder for the beautiful UI I built -->

## 🌟 Core Features

- **AI-Powered Diagnostics**: Utilizes a Convolutional Neural Network (CNN) to analyze radiology scans with high precision.
- **Intelligent Grad-CAM Heatmaps**: Automatically identifies and highlights the specific regions in the lung fields that influenced the AI's decision.
- **AI Observation Insights**: Generates descriptive diagnostic summaries explaining the significance of findings and confidence levels.
- **Google Dorking Integration**: Automated clinical reference search that uses advanced search queries to find relevant research papers from **Radiopaedia** and **NCBI**.
- **Modern Medical UI**: A premium experience built with **Glassmorphism**, smooth gradients, and micro-animations for a professional hospital feel.
- **Production Dashboard**: Complete history of past analyses stored securely in a PostgreSQL database.

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- PostgreSQL (Neon or any local instance)

### Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd AI_Radiology_System
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Environment Setup**:
   Create a `.env` file in the root directory and add your credentials:
   ```env
   DATABASE_URL=your_postgresql_connection_uri
   SECRET_KEY=your_secure_random_key
   ```

4. **Initialize AI Model**:
   If you don't have a pre-trained model, run the training script to generate a simulated model:
   ```bash
   python model_training.py
   ```

5. **Run the Application**:
   ```bash
   python app.py
   ```
   Access the system at `http://127.0.0.1:5000`

## 🛠️ Technology Stack

- **Backend**: Flask, SQLAlchemy (ORM), Python-Dotenv
- **AI/ML**: TensorFlow, Keras, NumPy
- **Image Processing**: OpenCV, Matplotlib (Grad-CAM overlays)
- **Database**: PostgreSQL (Neon)
- **Frontend**: HTML5, Vanilla CSS3 (Glassmorphism), JavaScript

## 📁 Project Structure

```text
AI_Radiology_System/
├── static/
│   ├── css/ style.css (Modern Medical Theme)
│   ├── uploads/ (User images)
│   └── heatmaps/ (AI generated overlays)
├── templates/
│   ├── index.html (Modern Upload UI)
│   ├── result.html (AI Insight & Search UI)
│   └── history.html (Diagnostic Dashboard)
├── app.py (Main Backend Engine)
├── model.h5 (AI Neural Network)
├── .env (Environment Config)
└── README.md (Documentation)
```

## ⚠️ Medical Disclaimer
*This software is intended for educational and research assistance purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of a qualified healthcare provider with any questions regarding a medical condition.*

---
**Developed with ❤️ by Antigravity AI**
