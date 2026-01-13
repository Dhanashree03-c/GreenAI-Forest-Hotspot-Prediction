# GreenAI – Forest Hotspot Confidence Prediction 
This project uses Artificial Intelligence and satellite-derived features to predict the confidence of forest fire hotspots.

Inspired by climate-tech platforms like Pachama, the system analyzes thermal signals to highlight high-risk areas and visually represent them on an interactive map.

## AI Approach
- Input features:
  - Latitude
  - Longitude
  - Brightness (thermal intensity)
  - Scan & Track (sensor geometry)
- Model:
  - Neural Network (TensorFlow/Keras)
- Output:
  - Confidence score (0–1)

## Web Application
Built using:
- Streamlit (UI)
- Plotly Mapbox (Visualization)

Features:
- Single prediction via sidebar input
- Batch prediction via CSV upload
- Color-coded confidence map

## Sustainable Development Goals
Supports:
- SDG 13 – Climate Action
- SDG 15 – Life on Land
- SDG 10 – Reduced Inequality (transparent monitoring)

## To Run
```bash
pip install -r requirements.txt
streamlit run app.py
