import gradio as gr
import pandas as pd
import joblib

# Load trained pipeline model
model = joblib.load("model.pkl")

def predict_sales(platform, year, genre, publisher,
                  na_sales, eu_sales, jp_sales, other_sales):

    df = pd.DataFrame([{
        "Platform": platform,
        "Year": year,
        "Genre": genre,
        "Publisher": publisher,
        "NA_Sales": na_sales,
        "EU_Sales": eu_sales,
        "JP_Sales": jp_sales,
        "Other_Sales": other_sales
    }])

    prediction = model.predict(df)[0]
    return float(round(prediction, 2))


iface = gr.Interface(
    fn=predict_sales,
    inputs=[
        gr.Textbox(label="Platform (PS4, Wii, etc.)"),
        gr.Number(label="Release Year"),
        gr.Textbox(label="Genre"),
        gr.Textbox(label="Publisher"),
        gr.Number(label="NA Sales"),
        gr.Number(label="EU Sales"),
        gr.Number(label="JP Sales"),
        gr.Number(label="Other Sales")
    ],
    outputs=gr.Number(label="Predicted Global Sales"),
    title="🎮 Video Game Global Sales Predictor",
    description="Predict global video game sales using a trained ML model."
)

iface.launch()
