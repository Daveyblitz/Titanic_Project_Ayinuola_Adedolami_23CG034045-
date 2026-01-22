from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load the trained model and preprocessing objects
model_path = os.path.join(os.path.dirname(__file__), 'model', 'titanic_survival_model.pkl')
with open(model_path, 'rb') as f:
    model_data = pickle.load(f)

model = model_data['model']
scaler = model_data['scaler']
le_sex = model_data['le_sex']
le_embarked = model_data['le_embarked']

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        try:
            # Get data from form
            pclass = int(request.form['pclass'])
            sex = request.form['sex']
            age = float(request.form['age'])
            fare = float(request.form['fare'])
            embarked = request.form['embarked']

            # Preprocessing
            # Encode categorical variables using the loaded encoders
            # Note: We need to handle potential unseen labels carefully, but for this simple app we assume standard inputs
            
            # Sex
            # le_sex expects ['female', 'male'] -> [0, 1] usually
            sex_encoded = le_sex.transform([sex])[0]
            
            # Embarked
            # le_embarked expects ['C', 'Q', 'S'] -> [0, 1, 2] usually
            embarked_encoded = le_embarked.transform([embarked])[0]

            # Create input array
            # Feature order: ['Pclass', 'Sex', 'Age', 'Fare', 'Embarked']
            # Note: Scaling was applied to Age and Fare in training
            
            # Prepare data for scaling
            # The scaler expects a dataframe or 2D array with columns matching fit structure if it was a dataframe, 
            # or just the columns it was fitted on.
            # In the training script: 
            # X_scaled[['Age', 'Fare']] = scaler.fit_transform(X[['Age', 'Fare']])
            # This means the scaler is fitted on 2 features (Age, Fare).
            
            to_scale = np.array([[age, fare]])
            scaled_features = scaler.transform(to_scale)
            age_scaled = scaled_features[0][0]
            fare_scaled = scaled_features[0][1]

            # Final feature vector
            features = np.array([[pclass, sex_encoded, age_scaled, fare_scaled, embarked_encoded]])

            # Predict
            pred_class = model.predict(features)[0]
            prediction = "Survived" if pred_class == 1 else "Did Not Survive"
            
        except Exception as e:
            prediction = f"Error: {e}"

    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
