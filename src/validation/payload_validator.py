"""
src/validation/payload_validator.py
----------------------------------
Utility module to validate input payloads before model inference.
"""

import numpy as np

def validate_payload(data):
    """
    Validate input payload against business rules.
    
    Rules:
    1. Input must match 4 features (Iris dataset).
    2. No missing values allowed.
    3. All inputs must be numeric.
    
    Args:
        data: List or array-like object representing a single sample.
        
    Raises:
        ValueError: If any validation rule is violated.
    """
    # 1. Feature Count check
    if len(data) != 4:
        raise ValueError(f"Payload validation failed: Expected 4 features, but got {len(data)}.")
    
    # 2 & 3. Numeric and Missing Value check
    for i, val in enumerate(data):
        # Numeric check
        if not isinstance(val, (int, float, np.number)):
            raise ValueError(f"Payload validation failed: Feature at index {i} is not numeric ('{val}').")
        
        # Missing value check
        if val is None or (isinstance(val, (float, np.number)) and np.isnan(val)):
            raise ValueError(f"Payload validation failed: Missing value detected at index {i}.")

    return True
