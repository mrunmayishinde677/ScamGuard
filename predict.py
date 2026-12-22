
import joblib

# Load the trained model
model = joblib.load("models/best_svm_model.pkl")

print("================================")
print(" FRAUD / SCAM MESSAGE DETECTOR")
print("================================")

# Enter a message
message = input("\nEnter your message: ")

# Predict the message
prediction = model.predict([message])[0]

# Display result
if prediction == 1:
    print("\nResult: SPAM / SUSPICIOUS MESSAGE")
else:
    print("\nResult: GENUINE MESSAGE")

