from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

# Load model and columns
model = pickle.load(open('model.pkl', 'rb'))
columns = pickle.load(open('columns.pkl', 'rb'))

app = Flask(__name__)


def prediction(feature_dict):
    input_df = pd.DataFrame([feature_dict])
    input_df = input_df.reindex(columns=columns, fill_value=0)
    pred_value = model.predict(input_df)[0]
    return round(float(pred_value), 2)


@app.route('/', methods=['GET', 'POST'])
def index():
    pred_value = None

    if request.method == 'POST':
        # Basic inputs
        ram = int(request.form['ram'])
        weight = float(request.form['weight'])
        touchscreen = 1 if request.form.get('touchscreen') else 0
        ips = 1 if request.form.get('ips') else 0

        company = request.form['company']
        typename = request.form['typename']
        opsys = request.form['opsys']
        cpu = request.form['cpuname']
        gpu = request.form['gpuname']

        # Start feature dictionary
        feature_dict = {
            'Ram': ram,
            'Weight': weight,
            'Touchscreen': touchscreen,
            'Ips': ips
        }

        # One-hot encoding lists (MUST MATCH TRAINING)
        company_list = ['Acer','Apple','Asus','Dell','HP','Lenovo','MSI','Other','Toshiba']
        typename_list = ['2 in 1 Convertible','Gaming','Netbook','Notebook','Ultrabook','Workstation']
        opsys_list = ['Linux','Other']
        cpu_list = ['AMD','Intel Core i3','Intel Core i5','Intel Core i7','Other']
        gpu_list = ['AMD','Intel','Nvidia']

        # One-hot encode company
        for item in company_list:
            feature_dict[f'Company_{item}'] = 1 if company == item.lower() else 0

        # One-hot encode type
        for item in typename_list:
            feature_dict[f'TypeName_{item}'] = 1 if typename == item.lower() else 0

        # One-hot encode OS
        for item in opsys_list:
            feature_dict[f'OpSys_{item}'] = 1 if opsys == item.lower() else 0

        # One-hot encode CPU
        for item in cpu_list:
            feature_dict[f'cpu_name_{item}'] = 1 if cpu == item.lower() else 0

        # One-hot encode GPU
        for item in gpu_list:
            feature_dict[f'gpu_name_{item}'] = 1 if gpu == item.lower() else 0

        # Predict
        pred_value = prediction(feature_dict)

        # Convert to LKR (if needed)
        pred_value = pred_value * 221

    return render_template('index.html', pred_value=pred_value)


if __name__ == '__main__':
    app.run(debug=True)
