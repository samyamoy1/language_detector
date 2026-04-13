import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

sentences = [
# Basic sentences
"I am happy",
"This is a good product",
"He is my friend",
"She likes music",
"They are playing outside",

# Daily conversation
"How are you doing today",
"I will call you later",
"Let us meet tomorrow",
"Can you help me please",
"I forgot my keys",

# Positive sentiment
"This product is amazing",
"I love this place",
"The movie was fantastic",
"What a wonderful experience",
"This food tastes great",

# Negative sentiment
"This is very bad",
"I hate this service",
"The product is terrible",
"It was a waste of money",
"This is disappointing",

# Neutral sentences
"I went to the market",
"It is raining outside",
"The book is on the table",
"He is reading a newspaper",
"The meeting starts at noon",

# Questions
"What is your name",
"Where do you live",
"Why are you late",
"How does this work",
"When will you arrive",

# Complex sentences
"Although it was raining, we went outside",
"I will succeed if I work hard",
"She did not come because she was sick",
"If you study well, you will pass",
"He kept running until he got tired",

# Formal English
"I would like to express my gratitude",
"Please accept my sincere apologies",
"It is a matter of great importance",
"We appreciate your cooperation",
"Kindly provide the required documents",

# Informal / slang
"That was super cool",
"I am kinda tired",
"This is awesome bro",
"No way that is true",
"That sucks man",

# Mixed vocabulary
"The quick brown fox jumps over the lazy dog",
"Technology is evolving rapidly",
"Artificial intelligence is the future",
"Data science is very powerful",
"Learning never stops",
# Basic sentences
"Je suis heureux",
"Ceci est un bon produit",
"Il est mon ami",
"Elle aime la musique",
"Ils jouent dehors",

# Daily conversation
"Comment allez-vous aujourd'hui",
"Je vous appellerai plus tard",
"Rendez-vous demain",
"Pouvez-vous m'aider s'il vous plaît",
"J'ai oublié mes clés",

# Positive sentiment
"Ce produit est incroyable",
"J'adore cet endroit",
"Le film était fantastique",
"Quelle expérience merveilleuse",
"Cette nourriture est délicieuse",

# Negative sentiment
"C'est très mauvais",
"Je déteste ce service",
"Le produit est terrible",
"C'était une perte d'argent",
"C'est décevant",

# Neutral sentences
"Je suis allé au marché",
"Il pleut dehors",
"Le livre est sur la table",
"Il lit un journal",
"La réunion commence à midi",

# Questions
"Quel est votre nom",
"Où habitez-vous",
"Pourquoi êtes-vous en retard",
"Comment cela fonctionne-t-il",
"Quand arriverez-vous",

# Complex sentences
"Bien qu'il pleuve, nous sommes sortis",
"Je réussirai si je travaille dur",
"Elle n'est pas venue parce qu'elle était malade",
"Si vous étudiez bien, vous réussirez",
"Il a couru jusqu'à ce qu'il soit fatigué",

# Formal English (French formal tone)
"Je voudrais exprimer ma gratitude",
"Veuillez accepter mes sincères excuses",
"C'est une question de grande importance",
"Nous apprécions votre coopération",
"Veuillez fournir les documents requis",

# Informal / slang
"C'était super cool",
"Je suis un peu fatigué",
"C'est génial mec",
"Pas possible que ce soit vrai",
"Ça craint mec",

# Mixed vocabulary
"Le renard brun rapide saute par-dessus le chien paresseux",
"La technologie évolue rapidement",
"L'intelligence artificielle est l'avenir",
"La science des données est très puissante",
"Apprendre ne s'arrête jamais",

# Basic sentences
"Estoy feliz",
"Este es un buen producto",
"Él es mi amigo",
"Ella ama la música",
"Ellos están jugando afuera",

# Daily conversation
"Cómo estás hoy",
"Te llamaré más tarde",
"Nos vemos mañana",
"Puedes ayudarme por favor",
"Olvidé mis llaves",

# Positive sentiment
"Este producto es increíble",
"Me encanta este lugar",
"La película fue fantástica",
"Qué experiencia tan maravillosa",
"Esta comida es deliciosa",

# Negative sentiment
"Esto es muy malo",
"Odio este servicio",
"El producto es terrible",
"Fue una pérdida de dinero",
"Esto es decepcionante",

# Neutral sentences
"Fui al mercado",
"Está lloviendo afuera",
"El libro está sobre la mesa",
"Él está leyendo un periódico",
"La reunión comienza al mediodía",

# Questions
"Cuál es tu nombre",
"Dónde vives",
"Por qué llegaste tarde",
"Cómo funciona esto",
"Cuándo llegarás",

# Complex sentences
"Aunque está lloviendo, salimos afuera",
"Tendré éxito si trabajo duro",
"Ella no vino porque estaba enferma",
"Si estudias bien, aprobarás",
"Él siguió corriendo hasta que se cansó",

# Formal tone
"Me gustaría expresar mi gratitud",
"Por favor acepta mis sinceras disculpas",
"Es un asunto de gran importancia",
"Apreciamos tu cooperación",
"Por favor proporciona los documentos requeridos",

# Informal / slang
"Eso fue súper genial",
"Estoy un poco cansado",
"Esto es increíble amigo",
"No puede ser verdad",
"Eso apesta amigo",

# Mixed vocabulary
"El rápido zorro marrón salta sobre el perro perezoso",
"La tecnología está evolucionando rápidamente",
"La inteligencia artificial es el futuro",
"La ciencia de datos es muy poderosa",
"Aprender nunca se detiene"]

labels=[0]*50 + [1]*50 + [2]*50

vectorizer=CountVectorizer(analyzer='char',ngram_range=(2,3))
X=vectorizer.fit_transform(sentences)

model=MultinomialNB()
model.fit(X,labels)

def user_enter_language(user_input):
    user_vectorized = vectorizer.transform([user_input])
    prediction = model.predict(user_vectorized)

    if prediction[0] == 1:
        return "French"
    elif prediction[0] == 2:
        return "Spanish"
    else:
        return "English"

user_input=input("enter the sentence")
result=user_enter_language(user_input)
print("language=",result)
