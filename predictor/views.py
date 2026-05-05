import joblib
import pandas as pd
import ast
import numpy as np
from django.shortcuts import render

# Load model
data = joblib.load('predictor/carbon_model.pkl')

model = data['model']
columns = data['columns']
encoders = data['encoders']

def home(request):
    return render(request, 'index.html')

def predict(request):
    if request.method == 'POST':
        input_data = request.POST.dict()
        input_data.pop('csrfmiddlewaretoken', None)
        
        # Create a list for the row data
        row_data = []
        
        # Process each column in the correct order
        for col in columns:
            if col in input_data:
                value = input_data[col]
                
                # Handle special list columns
                if col in ['Recycling', 'Cooking_With']:
                    try:
                        value = ast.literal_eval(value) if isinstance(value, str) and value.startswith('[') else value
                    except:
                        value = []
                
                # Apply encoding if this column has an encoder
                if col in encoders:
                    try:
                        value = encoders[col].transform([value])[0]
                    except:
                        # If value not in encoder classes, use first class
                        value = 0
                else:
                    # Convert to numeric
                    try:
                        value = float(value)
                    except:
                        value = 0
                
                row_data.append(value)
            else:
                # Column missing, use default
                row_data.append(0)
        
        # Create DataFrame
        df = pd.DataFrame([row_data], columns=columns)
        
        # Make prediction
        result = model.predict(df)[0]
        
        return render(request, 'index.html', {'result': round(result, 2)})
    
    return render(request, 'index.html')