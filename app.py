from flask import Flask, request, render_template
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")

def validate_inputs(data):
    errors = []

    if not (0 <= data["age"] <= 100):
        errors.append("Age must be between 0 and 100")

    if data["tenure"] < 0:
        errors.append("Tenure cannot be negative")

    if data["income"] < 0:
        errors.append("Income cannot be negative")

    binary_fields = [
        "callcard", "wireless", "voice", "pager",
        "internet", "callwait", "confer", "ebill"
    ]

    for field in binary_fields:
        if data[field] not in [0, 1]:
            errors.append(f"{field} must be 0 or 1")

    if data["address"] not in [0, 1, 2]:
        errors.append("Address must be 0 (Urban), 1 (Suburban), or 2 (Rural)")

    if data["ed"] not in [0, 1, 2]:
        errors.append("Education must be 0, 1, or 2")

    if data["custcat"] not in [0, 1, 2]:
        errors.append("Customer category must be 0, 1, or 2")

    return errors

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict_form", methods=["POST"])
def predict_form():
    try:
        data = {
            "tenure": int(request.form["tenure"]),
            "age": int(request.form["age"]),
            "address": int(request.form["address"]),
            "income": int(request.form["income"]),
            "ed": int(request.form["ed"]),
            "employ": int(request.form["employ"]),
            "equip": int(request.form["equip"]),
            "callcard": int(request.form["callcard"]),
            "wireless": int(request.form["wireless"]),
            "longmon": float(request.form["longmon"]),
            "tollmon": float(request.form["tollmon"]),
            "equipmon": float(request.form["equipmon"]),
            "cardmon": float(request.form["cardmon"]),
            "wiremon": float(request.form["wiremon"]),
            "longten": float(request.form["longten"]),
            "tollten": float(request.form["tollten"]),
            "cardten": float(request.form["cardten"]),
            "voice": int(request.form["voice"]),
            "pager": int(request.form["pager"]),
            "internet": int(request.form["internet"]),
            "callwait": int(request.form["callwait"]),
            "confer": int(request.form["confer"]),
            "ebill": int(request.form["ebill"]),
            "loglong": float(request.form["loglong"]),
            "logtoll": float(request.form["logtoll"]),
            "lninc": float(request.form["lninc"]),
            "custcat": int(request.form["custcat"])
        }

        errors = validate_inputs(data)
        if errors:
            return render_template("index.html", error=", ".join(errors))

        features = [[
            data["tenure"], data["age"], data["address"], data["income"],
            data["ed"], data["employ"], data["equip"], data["callcard"],
            data["wireless"], data["longmon"], data["tollmon"],
            data["equipmon"], data["cardmon"], data["wiremon"],
            data["longten"], data["tollten"], data["cardten"],
            data["voice"], data["pager"], data["internet"],
            data["callwait"], data["confer"], data["ebill"],
            data["loglong"], data["logtoll"], data["lninc"],
            data["custcat"]
        ]]

        prediction = model.predict(features)[0]
        result = "Customer Will Churn ❌" if prediction == 1 else "Customer Will Not Churn ✅"

        return render_template("index.html", prediction=result)

    except Exception as e:
        return render_template("index.html", error=str(e))

if __name__ == "__main__":
    app.run(debug=True)
