from flask import Flask, render_template, request
import numpy as np
# import joblib
import pickle


app = Flask(__name__)

# Load the model
model = pickle.load(open('model2.pkl', 'rb'))
# model = joblib.load('model1.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Fetch values in correct order (excluding 'Education' and 'Income')
        input_features = [
            float(request.form['HighBP']),
            float(request.form['HighChol']),
            float(request.form['CholCheck']),
            float(request.form['BMI']),
            float(request.form['Smoker']),
            float(request.form['Stroke']),
            float(request.form['HeartDiseaseorAttack']),
            float(request.form['PhysActivity']),
            float(request.form['Fruits']),
            float(request.form['Veggies']),
            float(request.form['HvyAlcoholConsump']),
            float(request.form['AnyHealthcare']),
            float(request.form['NoDocbcCost']),
            float(request.form['GenHlth']),
            float(request.form['MentHlth']),
            float(request.form['PhysHlth']),
            float(request.form['DiffWalk']),
            float(request.form['Sex']),
            float(request.form['Age'])
        ]

        # Predict
        prediction = model.predict([input_features])[0]

        result_text = "Positive for Diabetes" if prediction == 2 else "Negative for Diabetes"
        return render_template('result.html', prediction=result_text)

    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == '__main__':
    app.run(debug=True)
