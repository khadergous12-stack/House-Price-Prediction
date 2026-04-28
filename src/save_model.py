import joblib

def save(model):
    joblib.dump(model, "models/model.pkl")