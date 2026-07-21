from flask import Flask, request, jsonify, render_template
import joblib

app = Flask(__name__)

model = joblib.load("bacteria_model.pkl")

MODEL_ERROR = 5.77

latest_data = {
    "pm25": 0,
    "co2": 0,
    "temperature": 0,
    "humidity": 0,
    "prediction": 0
}

@app.route("/")
def home():
    return render_template(
        "index.html",
        data=latest_data
    )

@app.route("/data", methods=["POST"])
def receive_data():

    global latest_data

    data = request.json

    pm25 = data["pm25"]
    co2 = data["co2"]
    temp = data["temperature"]
    humidity = data["humidity"]

    prediction = model.predict(
        [[pm25, co2, temp, humidity]]
    )[0]

    latest_data = {
        "pm25": pm25,
        "co2": co2,
        "temperature": temp,
        "humidity": humidity,
        "prediction": round(prediction, 2)
    }

    return jsonify({
        "prediction": round(prediction, 2),
        "error": MODEL_ERROR
    })

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000
    )

model = joblib.load("bacteria_model.pkl")
print(model.feature_names_in_)