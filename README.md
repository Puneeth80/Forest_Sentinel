# 🍅 Forest Sentinel: Multimodal Biosecurity Prototype
**PhD Research Project | Automated Plant Disease Detection System**

## 📖 Overview
This repository hosts the prototype for a **Multimodal Biosecurity System** designed to protect crops (specifically Solanaceae/Tomato) from biological threats. It integrates **Satellite Imagery Analysis** for stress detection with **Deep Learning** for precision diagnosis.

## 🚀 Key Features
1.  **Geo-Spatial Scanning:** Simulates Sentinel-2 satellite data to calculate NDVI and detect environmental stress hotspots.
2.  **AI Vision Diagnosis:** Uses a custom-trained **ResNet50** model to classify tomato diseases with **98.9% Accuracy**.
3.  **Vision-Language Reporting:** Integrates **Salesforce BLIP** to generate natural language descriptions of the symptoms.
4.  **Smart Action Plan:** Automatically recommends specific treatments (fungicides, isolation, etc.) based on the diagnosis.

## 🛠️ Project Structure
- `notebooks/only_tomato.ipynb`: **Start Here.** The interactive demo notebook.
- `src/data_setup_tomato.py`: Automated ETL pipeline to download PlantVillage data.
- `src/vision_trainer_tomato.py`: Training script for the ResNet50 model.
- `src/multimodal_agent.py`: The inference engine combining Vision, Language, and Logic.

## 💻 How to Run
1.  **Clone the Repo:**
    ```bash
    git clone [https://github.com/YOUR_USERNAME/Forest_Sentinel.git](https://github.com/YOUR_USERNAME/Forest_Sentinel.git)
    cd Forest_Sentinel
    ```
2.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
3.  **Run the Demo:**
    Open `notebooks/only_tomato.ipynb` in Jupyter Lab.

## 👤 Author
**Puneeth Reddy**
PhD Researcher
