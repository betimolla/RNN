# Character-Level Text Generation using Recurrent Neural Networks

## Project Overview

This project demonstrates how a Recurrent Neural Network (RNN) can learn patterns in text and generate new text character by character. The model is trained on a small corpus (nursery rhyme text) and learns how characters follow each other in a sequence. After training, the model can generate new text that resembles the training data.

The system takes a short piece of starting text (called a *seed*) and predicts the next character repeatedly to build new sentences.

This project is designed to demonstrate:

* Sequential data modeling
* Character-level tokenization
* Sequence-to-sequence prediction
* Neural text generation

It is intended for educational purposes to help understand how RNN-based language models work.

---

# Objectives

The main objectives of this project are:

1. Convert raw text into numerical format that a neural network can understand.
2. Train a recurrent neural network to predict the next character in a sequence.
3. Generate new text using the trained model.
4. Understand how sequential models learn language patterns.

---

# Dataset

The dataset used in this project is a small nursery rhyme corpus:

```
twinkle twinkle little star
how i wonder what you are
up above the world so high
like a diamond in the sky
```

Because the dataset is small, the project focuses on demonstrating the learning process rather than producing perfect language generation.

---

# Project Pipeline

The system follows these steps:

1. Load the text dataset
2. Extract unique characters (vocabulary)
3. Convert characters to numerical representations
4. Create training sequences using a sliding window
5. Apply one-hot encoding
6. Train the RNN model
7. Generate text using the trained model

---

# Character-Level Tokenization

Instead of splitting text into words, the model works at the **character level**.

Example:

```
"star"
```

becomes

```
['s', 't', 'a', 'r']
```

Each character is assigned a numerical index.

Example mapping:

```
a -> 0
b -> 1
c -> 2
...
```

This allows the neural network to process text numerically.

---

# Sequence Creation

The model learns by looking at sequences of characters and predicting the next character.

Example with sequence length = 5

Input sequence:

```
"twink"
```

Target sequence:

```
"winkl"
```

The model learns relationships between consecutive characters.

---

# One-Hot Encoding

Characters are converted into one-hot vectors.

Example:

Vocabulary size = 5

```
a -> [1,0,0,0,0]
b -> [0,1,0,0,0]
c -> [0,0,1,0,0]
```

This representation allows the neural network to treat each character as a unique category.

---

# Model Architecture

The neural network used in this project consists of:

* **SimpleRNN Layer** – processes sequential data and maintains memory of previous characters.
* **Dense Layer** – converts the RNN output into probabilities for the next character.

Architecture:

```
Input (sequence of characters)
        ↓
SimpleRNN Layer
        ↓
Dense Layer (Softmax)
        ↓
Probability distribution of next character
```

The softmax function outputs probabilities for each possible character.

---

# Training Process

The model is trained using:

* **Loss Function:** Categorical Crossentropy
* **Optimizer:** Adam

During training, the model learns the probability distribution of characters following each sequence.

---

# Text Generation

After training, the model generates new text using the following process:

1. Provide an initial **seed text**.
2. Convert the seed into encoded format.
3. Predict the probability of the next character.
4. Sample a character from the probability distribution.
5. Append the character to the generated text.
6. Repeat the process.

Example seed:

```
twinkle twinkle
```

Generated text might look like:

```
twinkle twinkle little star
how i wonder what you are
up above the world so high
like a diamond in the sky
```

---

# Temperature Parameter

Temperature controls randomness during text generation.

| Temperature | Behavior                        |
| ----------- | ------------------------------- |
| 0.2         | Conservative (predictable text) |
| 0.5         | Balanced                        |
| 0.8         | Creative                        |
| >1.0        | Very random                     |

Lower temperature produces safer predictions, while higher temperature increases diversity.

---

# Example Input and Output

Seed Input:

```
twinkle twinkle
```

Generated Output (example):

```
twinkle twinkle little star
how i wonder what you are
up above the world so high
like a diamond in the sky
```

---

# Limitations

Because the dataset is very small, the model may sometimes generate:

* misspelled words
* repeated characters
* partially incorrect sentences

This is expected behavior for character-level models trained on limited data.

---

# Possible Improvements

The project can be improved by:

* Using **LSTM instead of SimpleRNN**
* Increasing dataset size
* Training for more epochs
* Using longer sequence lengths
* Using word-level tokenization

---

# Technologies Used

* Python
* NumPy
* TensorFlow
* Keras

---

# Learning Outcomes

By completing this project, you will understand:

* How neural networks process sequential data
* How text can be represented numerically
* How RNNs learn patterns in sequences
* How language models generate text

---

# Conclusion

This project provides a practical introduction to sequence modeling and neural text generation. Although the dataset is small, it demonstrates the core concepts behind modern language models and how recurrent neural networks can learn patterns in text data.

---
