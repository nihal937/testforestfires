import os
from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

application = Flask(__name__, template_folder="templates")
app = application

## import ridge regression and scaler
ridge_model = pickle.load(open("model//ridge.pkl", "rb"))
scaler = pickle.load(open("model//scaler.pkl", "rb"))

@app.route("/")
def index():
    return render_template(f"index.html")

@app.route("/predictdata", methods=["POST","GET"])
def predict_datapoint():
    if request.method == "POST":
        Temperature = float(request.form.get("Temperature"))
        RH = float(request.form.get("RH"))
        Ws = float(request.form.get("Ws"))
        Rain = float(request.form.get("Rain"))
        FFMC = float(request.form.get("FFMC"))
        DMC = float(request.form.get("DMC"))
        ISI = float(request.form.get("ISI"))
        Classes = float(request.form.get("Classes"))
        Region = float(request.form.get("Region"))
        new_data_scaled = scaler.transform([[Temperature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]])
        result = ridge_model.predict(new_data_scaled)[0]
        return render_template(f"home.html", result=result)
    else:
        return render_template(f"home.html")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)