from flask import Flask, request, jsonify, render_template
import joblib, pandas as pd
app = Flask(__name__)
model = joblib.load("best_premium_model.joblib")
@app.get("/")
def home():
    return render_template("index.html")
@app.post("/predict")
def predict():
    data=request.get_json(silent=True)
    required=["age","weight_kg","bmi","insurance_cover_lakh","policy_term_years"]
    if not isinstance(data,dict): return jsonify({"error":"Send a JSON object"}),400
    missing=[c for c in required if c not in data]
    if missing: return jsonify({"error":"Missing fields","fields":missing}),400
    try:
        row={c:float(data[c]) for c in required}
        if not (18<=row["age"]<=75 and 0<row["weight_kg"]<=300 and 10<=row["bmi"]<=80 and 0<row["insurance_cover_lakh"]<=100 and 1<=row["policy_term_years"]<=50):
            return jsonify({"error":"Input outside supported range"}),400
        row["age_group"]=pd.cut([row["age"]],bins=[17,30,45,60,75],labels=["18-30","31-45","46-60","61-75"])[0]
        result=float(model.predict(pd.DataFrame([row]))[0])
        return jsonify({"predicted_premium_inr":round(result,2),"currency":"INR"})
    except (TypeError,ValueError): return jsonify({"error":"All input values must be numeric"}),400
if __name__=="__main__": app.run(debug=True)
