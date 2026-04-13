# Language Detection using Naive Bayes

## Overview

This project implements a simple language detection model that classifies input text into English, French, or Spanish using character-level features and a Naive Bayes classifier.

## Features

* Multi-class classification (English, French, Spanish)
* Character n-gram based feature extraction
* Handles unknown words using pattern recognition
* Command-line input for real-time prediction

## Technologies Used

* Python
* NumPy
* scikit-learn

## Model Details

* Vectorization: CountVectorizer with character n-grams (2,3)
* Algorithm: Multinomial Naive Bayes
* Training Data: 150 sentences (50 per language)

## How It Works

1. Text is converted into character n-gram features
2. Model learns pattern distributions for each language
3. New input is transformed using the same vectorizer
4. Model predicts the most probable language

## Usage

```bash
python main.py
```

Enter a sentence when prompted to get the predicted language.

## Example

Input:

```
hola amigo
```

Output:

```
Language: Spanish
```

## Limitations

* Small dataset limits accuracy
* Mixed-language sentences may reduce prediction quality

## Future Improvements

* Add larger and more diverse datasets
* Include more languages
* Improve accuracy with advanced NLP techniques
* Build a web or GUI interface

## Author

Samyamoy Das
