import numpy as np

def predict_transaction(model, data):
    data = np.array(data).reshape(1, -1)
    prediction = model.predict(data)

    if prediction[0] == 1:
        return "Fraud ❌"
    else:
        return "Normal ✅"