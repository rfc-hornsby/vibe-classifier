import pickle

with open('vibe_model.pkl', 'rb') as f:
    model = pickle.load(f)

print("Vibe Classifier ready. Type a scene description.")
print("(type 'quit' to exit)\n")

while True:
    user_input=input("Describe the vibe: ")
    if user_input.lower()=='quit':
        break
    prediction=model.predict([user_input])
    print(f"  --> Vibe: {prediction[0]}\n")