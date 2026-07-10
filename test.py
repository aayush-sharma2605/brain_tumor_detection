from predict import load_model, predict

model = load_model()

cls, conf, probs, color = predict(model, "test.jpg")

print(cls)
print(conf)
print(probs)
