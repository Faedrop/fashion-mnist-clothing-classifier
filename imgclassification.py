# SIMPLE CLOTHING CLASSIFIER IN PYTHON

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

print("Tools ready! TensorFlow version:", tf.__version__)

print("\nDownloading 70,000 clothing pictures...")


(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.fashion_mnist.load_data()

print(f"Training images: {train_images.shape}")  # 60,000 pictures, 28x28 pixels each
print(f"Test images: {test_images.shape}")       # 10,000 pictures for testing

class_names = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
]

print("We can recognize these clothes:", class_names)

print(f"\nLooking at picture 0...")
print(f"It's labeled as: {class_names[train_labels[0]]}")
print(f"Picture size: {train_images[0].shape}")
print(f"Pixel values go from {train_images[0].min()} to {train_images[0].max()}")

print("\nCleaning up pictures...")
print("Before cleanup - pixel values:", train_images[0].max())


train_images = train_images / 255.0
test_images = test_images / 255.0

print("After cleanup - pixel values:", train_images[0].max())

print("\nBuilding the artificial brain...")

model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28)),
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.1),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.1),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(10,activation='softmax')
])

print("Brain built with 3 layers!")


print("\nBrain architecture:")
model.summary()


print("\nSetting up learning rules...")

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("Learning rules set up!")


print("\nStarting training...")
print("The brain will look at all 60,000 pictures 5 times")

history = model.fit(
    train_images,
    train_labels,
    epochs=50,
    batch_size=32,
    verbose=1
)

print("Training complete!")


print("\nTesting on pictures the brain has never seen...")

test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)
print(f"\nTest accuracy: {test_acc:.2%}")

if test_acc > 0.85:
    print("🎉 Excellent! Your brain is really smart!")
elif test_acc > 0.75:
    print("👍 Pretty good! Your brain learned well!")
else:
    print("🤔 Not bad for a first try!")


print("\nLet's test your brain on some random pictures...")

def predict_clothing(image_index):
    """
    Use our trained brain to guess what a picture shows
    """

    img = test_images[image_index]
    actual = test_labels[image_index]
    
   
    img = np.expand_dims(img, 0)
    

    predictions = model.predict(img, verbose=0)
    
 
    predicted_class = np.argmax(predictions[0])
    confidence = np.max(predictions[0])
    
   
    print(f"\nPicture #{image_index}:")
    print(f"Brain's guess: {class_names[predicted_class]} ({confidence:.1%} confident)")
    print(f"Actually is: {class_names[actual]}")
    
    if predicted_class == actual:
        print("✅ CORRECT!")
    else:
        print("❌ Wrong guess")
    
    return predicted_class

print("\n🎮 Testing on random pictures:")
for i in range(5):
    random_index = np.random.randint(0, len(test_images))
    predict_clothing(random_index)

print("\n💾 Saving your trained model...")
model.save('my_clothing_classifier.keras')
print("Model saved!")

print(f"\nYour final accuracy: {test_acc:.1%}")

print("\n📊 Training progress:")
for i, acc in enumerate(history.history['accuracy']):
    print(f"Round {i+1}: {acc:.1%} correct")