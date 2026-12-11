
from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load model
model = joblib.load('car_model.lb')

# Read dataset
car = pd.read_csv('Cleaned_car.csv')

# Dropdown values
companies = sorted(car['company'].dropna().unique())
names = sorted(car['name'].dropna().unique())
years = sorted(car['year'].dropna().unique(), reverse=True)
fuel_types = sorted(car['fuel_type'].dropna().unique())


@app.route('/')
def index():
    return render_template(
        'index.html',
        companies=companies,
        names=names,
        years=years,
        fuel_types=fuel_types
    )


@app.route('/predict', methods=['POST'])
def predict():

    name = request.form.get('name')
    company = request.form.get('company')
    year = int(request.form.get('year'))
    fuel_type = request.form.get('fuel_type')
    kms_driven = int(request.form.get('kms_driven'))

    input_data = pd.DataFrame(
        [[name, company, year, kms_driven, fuel_type]],
        columns=['name', 'company', 'year', 'kms_driven', 'fuel_type']
    )

    prediction = model.predict(input_data)[0]

    prediction = round(prediction)

    return render_template(
        'index.html',
        companies=companies,
        names=names,
        years=years,
        fuel_types=fuel_types,
        prediction=prediction
    )


if __name__ == '__main__':
    app.run(debug=True)
