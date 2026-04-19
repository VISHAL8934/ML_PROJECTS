# from flask import Flask, render_template, request, jsonify
# import pandas as pd
# import numpy as np
# import pickle
# import os

# app = Flask(__name__)

# # ── Load model ──────────────────────────────────────────────────────────────
# MODEL_PATH = 'LinearRegressionModel.pkl'

# try:
#     with open(MODEL_PATH, 'rb') as f:          # 'rb' = read binary  ✅
#         model = pickle.load(f)
#     print("✅ Model loaded successfully")
# except FileNotFoundError:
#     model = None
#     print("⚠️  Model file not found. Train and save the model first.")

# # ── Static data for dashboard charts ────────────────────────────────────────
# COMPANIES   = ['Maruti', 'Hyundai', 'Honda', 'Toyota', 'Ford',
#                'Volkswagen', 'Tata', 'Mahindra', 'BMW', 'Mercedes']

# FUEL_TYPES  = ['Petrol', 'Diesel', 'CNG', 'LPG', 'Electric']

# SAMPLE_CARS = [
#     {'name': 'Maruti Suzuki Swift',  'company': 'Maruti',     'year': 2019, 'kms': 30000,  'fuel': 'Petrol'},
#     {'name': 'Hyundai i20 Asta',     'company': 'Hyundai',    'year': 2018, 'kms': 45000,  'fuel': 'Petrol'},
#     {'name': 'Honda City ZX',        'company': 'Honda',      'year': 2017, 'kms': 60000,  'fuel': 'Petrol'},
#     {'name': 'Toyota Innova Crysta', 'company': 'Toyota',     'year': 2020, 'kms': 25000,  'fuel': 'Diesel'},
#     {'name': 'Ford EcoSport SE',     'company': 'Ford',       'year': 2016, 'kms': 75000,  'fuel': 'Petrol'},
#     {'name': 'Tata Nexon XZ',        'company': 'Tata',       'year': 2021, 'kms': 15000,  'fuel': 'Petrol'},
#     {'name': 'Mahindra Scorpio S10', 'company': 'Mahindra',   'year': 2015, 'kms': 90000,  'fuel': 'Diesel'},
#     {'name': 'Volkswagen Polo GT',   'company': 'Volkswagen', 'year': 2018, 'kms': 50000,  'fuel': 'Petrol'},
# ]


# def predict_price(name, company, year, kms, fuel):
#     if model is None:
#         return None
#     df = pd.DataFrame(
#         [[name, company, int(year), int(kms), fuel]],
#         columns=['name', 'company', 'year', 'kms_driven', 'fuel_type']
#     )
#     price = model.predict(df)[0]
#     return max(0, round(price))


# # ── Routes ───────────────────────────────────────────────────────────────────
# @app.route('/')
# def index():
#     # Pre-compute sample predictions for dashboard
#     predictions = []
#     for c in SAMPLE_CARS:
#         p = predict_price(c['name'], c['company'], c['year'], c['kms'], c['fuel'])
#         predictions.append({**c, 'price': p or 0})

#     # Avg price by company (from samples)
#     company_avg = {}
#     for p in predictions:
#         company_avg.setdefault(p['company'], []).append(p['price'])
#     company_avg = {k: int(np.mean(v)) for k, v in company_avg.items()}

#     # Price by year trend (hypothetical Maruti Swift)
#     year_trend = []
#     for yr in range(2012, 2022):
#         p = predict_price('Maruti Suzuki Swift', 'Maruti', yr, 50000, 'Petrol')
#         year_trend.append({'year': yr, 'price': p or 0})

#     return render_template('dashboard.html',
#                            predictions=predictions,
#                            company_avg=company_avg,
#                            year_trend=year_trend,
#                            companies=COMPANIES,
#                            fuel_types=FUEL_TYPES,
#                            model_loaded=model is not None)


# @app.route('/predict', methods=['POST'])
# def predict():
#     data = request.get_json()
#     try:
#         price = predict_price(
#             data['name'], data['company'],
#             data['year'], data['kms'], data['fuel']
#         )
#         if price is None:
#             return jsonify({'error': 'Model not loaded'}), 500
#         return jsonify({'price': price})
#     except Exception as e:
#         return jsonify({'error': str(e)}), 400


# if __name__ == '__main__':
#     app.run(debug=True, port=5000)





from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import pickle
import os

app = Flask(__name__)

# ── Load model ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'LinearRegressionModel.pkl')

try:
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print("✅ Model loaded successfully")
except Exception as e:
    model = None
    print("⚠️ Model load error:", e)

# ── Static data ─────────────────────────────────────────────
COMPANIES = ['Maruti', 'Hyundai', 'Honda', 'Toyota', 'Ford',
             'Volkswagen', 'Tata', 'Mahindra', 'BMW', 'Mercedes']

FUEL_TYPES = ['Petrol', 'Diesel', 'CNG', 'LPG', 'Electric']

SAMPLE_CARS = [
    {'name': 'Maruti Suzuki Swift',  'company': 'Maruti',     'year': 2019, 'kms': 30000,  'fuel': 'Petrol'},
    {'name': 'Hyundai i20 Asta',     'company': 'Hyundai',    'year': 2018, 'kms': 45000,  'fuel': 'Petrol'},
    {'name': 'Honda City ZX',        'company': 'Honda',      'year': 2017, 'kms': 60000,  'fuel': 'Petrol'},
    {'name': 'Toyota Innova Crysta', 'company': 'Toyota',     'year': 2020, 'kms': 25000,  'fuel': 'Diesel'},
    {'name': 'Ford EcoSport SE',     'company': 'Ford',       'year': 2016, 'kms': 75000,  'fuel': 'Petrol'},
    {'name': 'Tata Nexon XZ',        'company': 'Tata',       'year': 2021, 'kms': 15000,  'fuel': 'Petrol'},
    {'name': 'Mahindra Scorpio S10', 'company': 'Mahindra',   'year': 2015, 'kms': 90000,  'fuel': 'Diesel'},
    {'name': 'Volkswagen Polo GT',   'company': 'Volkswagen', 'year': 2018, 'kms': 50000,  'fuel': 'Petrol'},
]

# ── Prediction Function ─────────────────────────────────────
def predict_price(name, company, year, kms, fuel):
    if model is None:
        return None

    try:
        df = pd.DataFrame(
            [[name, company, int(year), int(kms), fuel]],
            columns=['name', 'company', 'year', 'kms_driven', 'fuel_type']
        )

        price = model.predict(df)[0]
        return round(price)

    except Exception as e:
        print("Prediction error:", e)
        return None

# ── Routes ──────────────────────────────────────────────────
@app.route('/')
def index():
    predictions = []

    for c in SAMPLE_CARS:
        p = predict_price(c['name'], c['company'], c['year'], c['kms'], c['fuel'])
        predictions.append({**c, 'price': p or 0})

    # Company avg
    company_avg = {}
    for p in predictions:
        company_avg.setdefault(p['company'], []).append(p['price'])

    company_avg = {k: int(np.mean(v)) for k, v in company_avg.items()}

    # Year trend
    year_trend = []
    for yr in range(2012, 2022):
        p = predict_price('Maruti Suzuki Swift', 'Maruti', yr, 50000, 'Petrol')
        year_trend.append({'year': yr, 'price': p or 0})

    return render_template(
        'dashboard.html',
        predictions=predictions,
        company_avg=company_avg,
        year_trend=year_trend,
        companies=COMPANIES,
        fuel_types=FUEL_TYPES,
        model_loaded=model is not None
    )

# ── Prediction API ──────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        # Basic validation
        if not data:
            return jsonify({'error': 'No input data'}), 400

        price = predict_price(
            data.get('name'),
            data.get('company'),
            data.get('year'),
            data.get('kms'),
            data.get('fuel')
        )

        if price is None:
            return jsonify({'error': 'Prediction failed'}), 500

        return jsonify({'price': price})

    except Exception as e:
        return jsonify({'error': str(e)}), 400

# ── Run App ─────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, port=5000)