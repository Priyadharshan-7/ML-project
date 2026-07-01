from flask import Flask, request, render_template_string
import pickle

app = Flask(__name__)

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vector.pkl", "rb") as f:
    vectorizer = pickle.load(f)

HTML = """
<!doctype html>
<html>
<head>
    <title>ML Model App</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; }
        textarea { width: 100%; max-width: 700px; height: 140px; }
        button { padding: 10px 18px; margin-top: 10px; }
        .box { max-width: 760px; }
    </style>
</head>
<body>
    <div class="box">
        <h2>ML Model Deployment App</h2>
        <form action="/predict" method="post">
            <textarea name="text" placeholder="Enter text here..."></textarea><br>
            <button type="submit">Predict</button>
        </form>
        {% if prediction is not none %}
        <h3>Prediction: {{ prediction }}</h3>
        {% endif %}
    </div>
</body>
</html>
"""

@app.route("/")
def home():
    return render_template_string(HTML, prediction=None)

@app.route("/predict", methods=["POST"])
def predict():
    text = request.form.get("text", "")
    X = vectorizer.transform([text])
    pred = model.predict(X)
    prediction = pred[0] if len(pred) else ""
    return render_template_string(HTML, prediction=prediction)

@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(force=True)
    text = data.get("text", "")
    X = vectorizer.transform([text])
    pred = model.predict(X)
    return {"prediction": pred[0] if len(pred) else None}

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)