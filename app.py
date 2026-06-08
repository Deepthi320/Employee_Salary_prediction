from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd

app = Flask(__name__)

# Load the saved ML model items
artifacts = joblib.load('advanced_salary_artifacts.pkl')
model = artifacts['model']
encoders = artifacts['encoders']
master_skills = artifacts['master_skills']
model_features = artifacts['model_features']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        # Extract fields from frontend
        experience = float(data['experience'])
        education = data['education']
        job_role = data['job_role']
        location = data['location']
        user_skills = data['skills']
        
        # Securely transform text to encoded numbers
        encoded_edu = encoders['Education'].transform([education])[0] if education in encoders['Education'].classes_ else 0
        encoded_role = encoders['JobRole'].transform([job_role])[0] if job_role in encoders['JobRole'].classes_ else 0
        encoded_loc = encoders['Location'].transform([location])[0] if location in encoders['Location'].classes_ else 0

        # Construct feature dictionary
        input_dict = {
            'Experience': experience,
            'Education': encoded_edu,
            'JobRole': encoded_role,
            'Location': encoded_loc
        }
        
        # Turn skills list into 1s and 0s
        for skill in master_skills:
            input_dict[skill] = 1 if skill in user_skills else 0
            
        # Convert to DataFrame with matching columns order
        input_df = pd.DataFrame([input_dict])[model_features]
        
        # Predict price
        prediction = model.predict(input_df)
        
        return jsonify({'predicted_salary': round(prediction[0], 2)})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)