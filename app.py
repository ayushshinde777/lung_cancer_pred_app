from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

with open("lung_cancer_model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    if request.method == "POST":
        try:
            gender = 1 if request.form["gender"] == "M" else 0
            age = int(request.form["age"])
            features = [
                gender,
                age,
                int(request.form["smoking"]),
                int(request.form["yellow_fingers"]),
                int(request.form["anxiety"]),
                int(request.form["peer_pressure"]),
                int(request.form["chronic_disease"]),
                int(request.form["fatigue"]),
                int(request.form["allergy"]),
                int(request.form["wheezing"]),
                int(request.form["alcohol"]),
                int(request.form["coughing"]),
                int(request.form["sob"]),  
                int(request.form["swallowing"]),
                int(request.form["chest_pain"])
            ]
            prediction = model.predict([np.array(features)])
            result = "Lung Cancer: YES" if prediction[0] == 1 else "Lung Cancer: NO"
        except Exception as e:
            result = f"Error: {str(e)}"
    return render_template("home.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
