


import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense
from tensorflow.keras.utils import to_categorical




text = """twinkle twinkle little star
how i wonder what you are
up above the world so high
like a diamond in the sky"""

print("Length of text:", len(text))



chars = sorted(list(set(text)))
vocab_size = len(chars)

print("Vocabulary:", chars)
print("Vocabulary size:", vocab_size)

# Create mappings
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for ch, i in char_to_idx.items()}
encoded_text = np.array([char_to_idx[c] for c in text])
seq_length = 20   # Length of input sequence

X = []
Y = []

for i in range(len(encoded_text) - seq_length):
    X.append(encoded_text[i:i+seq_length])
    Y.append(encoded_text[i+1:i+seq_length+1])

X = np.array(X)
Y = np.array(Y)

print("X shape before encoding:", X.shape)
print("Y shape before encoding:", Y.shape)

X = to_categorical(X, num_classes=vocab_size)
Y = to_categorical(Y, num_classes=vocab_size)

print("X shape after encoding:", X.shape)
print("Y shape after encoding:", Y.shape)

model = Sequential([
    SimpleRNN(128, return_sequences=True, input_shape=(seq_length, vocab_size)),
    Dense(vocab_size, activation='softmax')
])

model.summary()

model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.fit(X, Y, epochs=50, batch_size=32)

def generate_text(model, seed_text, length=200, temperature=1.0):
    
    generated = seed_text
    
    for _ in range(length):
        
       
        input_text = generated[-seq_length:]
        
      
        encoded = [char_to_idx[c] for c in input_text]
        
      
        encoded = to_categorical(encoded, num_classes=vocab_size)
        
      
        encoded = np.expand_dims(encoded, axis=0)
        
     
        predictions = model.predict(encoded, verbose=0)[0]
        
   
        predictions = predictions[-1]
        
        
        predictions = np.log(predictions + 1e-8) / temperature
        predictions = np.exp(predictions)
        predictions = predictions / np.sum(predictions)
        
       
        next_index = np.random.choice(range(vocab_size), p=predictions)
        next_char = idx_to_char[next_index]
        
       
        generated += next_char
    
    return generated
seed = "twinkle twinkle "
print("\nGenerated Text:\n")
print(generate_text(model, seed_text=seed, length=300, temperature=0.8))
