from preprocessing import clean_text

message = "CONGRATULATIONS!!! You have WON a FREE prize."

cleaned_message = clean_text(message)

print("Original message:", message)

print("Cleaned message:", cleaned_message)