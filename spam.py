
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from wordcloud import WordCloud
import pickle
from preprocess import MAX_LEN, clean_text

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from keras.callbacks import EarlyStopping, ReduceLROnPlateau

import warnings
warnings.filterwarnings('ignore')



data = pd.read_csv('spam_ham_dataset.csv')
data.head()


data.shape


sns.countplot(x='label', data=data)
plt.show()


ham_data = data[data['label'] == 'ham']
# print(ham_data.shape)
spam_data = data[data['label']=='spam']
# print(spam_data.shape)

ham_msg_balanced = ham_data.sample(n=len(spam_data), random_state=42)
balanced_data = pd.concat([ham_msg_balanced, spam_data]).reset_index(drop=True)

sns.countplot(x='label', data=balanced_data)
plt.title("Balanced Distribution of Spam and Ham Emails")
plt.xticks(ticks=[0, 1], labels=['Ham (Not Spam)', 'Spam'])
# plt.show()


balanced_data['text'] = balanced_data['text'].apply(clean_text)
balanced_data.head()


def plot_wordcloud(data,label):
    email_data = " ".join(data['text'])
    wc = WordCloud(background_color='black', max_words=100, width=800, height=400).generate(email_data)
    plt.figure(figsize=(7,7))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.title(f'this is word cloud for {label} emails')
    plt.show()

plot_wordcloud(balanced_data[balanced_data['label']=='ham'], label='ham')
plot_wordcloud(balanced_data[balanced_data['label']=='spam'], label='spam')

from sklearn.model_selection import train_test_split

train_X, test_X, train_Y, test_Y = train_test_split(
    balanced_data['text'], balanced_data['label'], test_size=0.2, random_state=42
)

tokenizer = Tokenizer()
tokenizer.fit_on_texts(train_X)

train_sequences = tokenizer.texts_to_sequences(train_X)
test_sequences = tokenizer.texts_to_sequences(test_X)

max_len = MAX_LEN
train_sequences = pad_sequences(train_sequences, maxlen=max_len, padding='post', truncating='post')
test_sequences = pad_sequences(test_sequences, maxlen=max_len, padding='post', truncating='post')

train_Y = (train_Y == 'spam').astype(int)
test_Y = (test_Y == 'spam').astype(int)

model = tf.keras.Sequential([
    tf.keras.layers.Embedding(input_dim=len(tokenizer.word_index) + 1, output_dim=32, input_length=max_len),
    tf.keras.layers.LSTM(16),
    tf.keras.layers.Dense(32,activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')

])

model.compile(
    loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
    optimizer='adam',
    metrics=['accuracy']
)

model.summary()


es = EarlyStopping(patience=3, monitor='val_accuracy', restore_best_weights=True)
lr = ReduceLROnPlateau(patience=2, monitor='val_loss', factor=0.5, verbose=0)

history = model.fit(
    train_sequences, train_Y,
    validation_data=(test_sequences, test_Y),
    epochs=20,
    batch_size=32,
    callbacks=[lr, es]
)

test_loss, test_accuracy = model.evaluate(test_sequences, test_Y)
print('Test Loss :',test_loss)
print('Test Accuracy :',test_accuracy)

#saving the model and tokenizer
#pickle isiliye use kr rhe hai coz tokenizer ko save krne ka koi direct method nhi hai and json text format me store krta hai

model.save("models/spam_model.keras")
with open("models/tokenizer.pkl","wb") as f:
    pickle.dump(tokenizer,f) 


plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend()
plt.show()

raw_email = "Subject: Meeting notes\nHi Alex, I’ve attached the notes from today’s team meeting. Let me know if you have any questions. Thanks, Sam"
email = [clean_text(raw_email)]
sequence = tokenizer.texts_to_sequences(email)
padded = pad_sequences(
    sequence,
    maxlen=max_len,
    padding="post",
    truncating="post"
)

spam_probability = float(model.predict(padded, verbose=0)[0][0])

if spam_probability >= 0.5:
    print(f"Spam ({spam_probability:.1%} probability)")
else:
    print(f"Not spam ({1 - spam_probability:.1%} probability)")


