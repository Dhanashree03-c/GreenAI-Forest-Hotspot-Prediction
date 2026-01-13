import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import plotly.express as px

features = ['latitude', 'longitude', 'brightness', 'scan', 'track']

st.title("Forest Hotspot Confidence Prediction")
st.write("Predict high confidence hotspots for forest areas based on satellite data.")

# Load trained model and scaler
model = tf.keras.models.load_model('forest_conf_model.h5')
scaler = joblib.load('scaler.save')

# User input
st.sidebar.header("Enter Satellite Data")
latitude = st.sidebar.number_input("Latitude", value=0.0)
longitude = st.sidebar.number_input("Longitude", value=0.0)
brightness = st.sidebar.number_input("Brightness", value=300.0)
scan = st.sidebar.number_input("Scan", value=1.0)
track = st.sidebar.number_input("Track", value=1.0)

user_input = np.array([[latitude, longitude, brightness, scan, track]])
user_input_scaled = scaler.transform(user_input)

pred_prob = model.predict(user_input_scaled)[0][0]
pred_class = "High Confidence Hotspot" if pred_prob >= 0.5 else "Low Confidence Hotspot"

st.subheader("Prediction Result")
st.write(f"**Class:** {pred_class}")
st.write(f"**Probability:** {pred_prob*100:.2f}%")

# Optional: Batch upload CSV for multiple points
uploaded_file = st.file_uploader("Or upload CSV to predict multiple points", type=['csv'])

if uploaded_file is None:
    # Show SINGLE prediction map
    map_df = pd.DataFrame({
        'latitude': [latitude],
        'longitude': [longitude],
        'confidence': [pred_prob]
    })

    fig = px.scatter_mapbox(
        map_df,
        lat="latitude",
        lon="longitude",
        size="confidence",
        color="confidence",
        range_color=[0, 1],
        color_continuous_scale="RdYlGn",
        size_max=18,
        zoom=3,
        mapbox_style="open-street-map"
    )
    st.plotly_chart(fig)

else:
    # Show BATCH prediction map
    batch_df = pd.read_csv(uploaded_file)

    required_cols = ['latitude','longitude','brightness','scan','track']
    if all(col in batch_df.columns for col in required_cols):

        batch_features = batch_df[required_cols].values
        batch_scaled = scaler.transform(batch_features)
        preds = model.predict(batch_scaled).flatten()

        batch_df['confidence'] = preds
        batch_df['confidence_%'] = (batch_df['confidence'] * 100).round(2)
        
        st.subheader("Batch Prediction Results")
        st.dataframe(batch_df)

        fig = px.scatter_mapbox(
            batch_df,
            lat="latitude",
            lon="longitude",
            size="confidence",
            color="confidence",
            range_color=[0, 1],
            color_continuous_scale="RdYlGn",
            size_max=18,
            zoom=3,
            mapbox_style="open-street-map"
        )
        st.plotly_chart(fig)

    else:
        st.error(f"CSV must contain columns: {', '.join(required_cols)}")
