import joblib

m = joblib.load("classifier.joblib")
print("Type :", type(m))
print("Features :", getattr(m, "feature_names_in_", "pas de noms de features"))
if hasattr(m, "steps"):
    print("Pipeline :", m.steps)