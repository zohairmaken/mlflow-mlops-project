"""
src/models/inference.py
-----------------------
Module to handle model inference with pre-prediction payload validation.
"""

from src.validation.payload_validator import validate_payload
import numpy as np

def make_prediction(model, data):
    """
    Perform model inference after validating the input data.
    
    Args:
        model: Trained model object (scikit-learn).
        data: Input features (single sample as list or array).
        
    Returns:
        Predicted class label.
        
    Raises:
        ValueError: If validation fails.
    """
    # 1. Validate payload (Task 6)
    validate_payload(data)
    
    # 2. Reshape data for single sample prediction
    data_reshaped = np.array(data).reshape(1, -1)
    
    # 3. Predict
    prediction = model.predict(data_reshaped)
    return prediction[0]
