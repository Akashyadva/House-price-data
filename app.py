from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
import pandas as pd
import pickle
import numpy as np

app = FastAPI(title="House Price Predictor")

# Global data/model load
data = pd.read_csv('Cleaned_data.csv')
pipe = pickle.load(open('RidgeModel.pkl', 'rb'))

@app.get("/")
async def index():
    locations = sorted(data['location'].unique())
    html = f"""
    <!DOCTYPE html>
    <html><head><title>House Predictor</title></head>
    <body>
        <h1>Bangalore House Price Predictor</h1>
        <form action="/predict" method="POST">
            <select name="location" required>
                <option value="">Select Location</option>
                {''.join([f'<option value="{loc}">{loc}</option>' for loc in locations])}
            </select><br><br>
            <select name="bhk" required>
                <option value="2">2 BHK</option>
                <option value="3">3 BHK</option>
                <option value="4">4 BHK</option>
            </select><br><br>
            <input type="number" name="bath" step="0.5" placeholder="Bathrooms" required><br><br>
            <input type="number" name="total_sqft" placeholder="Total Sqft" required><br><br>
            <button type="submit">Predict Price</button>
        </form>
    </body></html>
    """
    return HTMLResponse(html)

@app.post("/predict")
async def predict(
    location: str = Form(...),
    bhk: int = Form(...),
    bath: float = Form(...),
    total_sqft: float = Form(...)
):
    input_df = pd.DataFrame(
        [[location, total_sqft, bath, bhk]],
        columns=['location', 'total_sqft', 'bath', 'bhk']
    )
    prediction = pipe.predict(input_df)[0] * 1e5
    return {"location": location, "predicted_price": f"₹{np.round(prediction,2):,}"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=5000, reload=True)

