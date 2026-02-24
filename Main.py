from sentence_transformers import SentenceTransformer #bert transformer model
from QuantumSelfAttention import QuantumCircuit #importing hybrid quantum + self attention layer
import numpy as np
import pandas as pd
import pickle
import os
from keras.utils.np_utils import to_categorical
from keras.layers import Dense, Dropout, Activation, Flatten, LSTM, Bidirectional, GRU, RepeatVector
from keras.models import Sequential, load_model, Model
from keras.callbacks import ModelCheckpoint
from keras.layers import Convolution2D
from keras.layers import  MaxPooling2D
from sklearn.model_selection import train_test_split

#=================flask code starts here
from flask import Flask, render_template, request, redirect, url_for, session,send_from_directory

app = Flask(__name__)
app.secret_key = 'welcome'

bert_model = SentenceTransformer('sentence-transformers/bert-base-nli-mean-tokens')
dataset = pd.read_csv("Dataset/moviereviews.csv")
labels = ['Positive', 'Negative']
X = np.load("model/bert_X.npy")
Y = np.load("model/Y.npy")
indices = np.arange(X.shape[0])
np.random.shuffle(indices)#shuffle dataset based on random indices
X = X[indices]
Y = Y[indices]
Y = to_categorical(Y)
#split data into train and test
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2) #split dataset into train and test
data = np.load("model/data.npy", allow_pickle=True)
X_train, X_test, y_train, y_test = data
X_train1 = np.reshape(X_train, (X_train.shape[0], 16, 16, 3))
X_test1 = np.reshape(X_test, (X_test.shape[0], 16, 16, 3))

def getModel():
    extension_model = Sequential()
    #adding classic Neural Network layer to perform features filtration
    extension_model.add(Convolution2D(32, (3, 3), input_shape = (X_train1.shape[1], X_train1.shape[2], X_train1.shape[3]), activation = 'relu'))
    #adding max layer to collect relevant filtered features from previoius NN layer
    extension_model.add(MaxPooling2D(pool_size = (2, 2)))
    #adding CNN layer to further optimize features
    extension_model.add(Convolution2D(32, (3, 3), activation = 'relu'))
    extension_model.add(MaxPooling2D(pool_size = (2, 2)))
    extension_model.add(Flatten())
    extension_model.add(RepeatVector(3))
    #adding self-attention + quantum circuit hybrid layer to improve text classification
    extension_model.add(QuantumCircuit(return_sequences=True,name='QuantumCircuit'))
    #adding extra BIGRU layer
    extension_model.add(Bidirectional(GRU(32)))
    #adding fully connected dense layer to predict class label
    extension_model.add(Dense(units = 64, activation = 'relu'))
    extension_model.add(Dense(units = y_train.shape[1], activation = 'softmax'))
    #compiling, training and loading model
    extension_model.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])
    extension_model.load_weights("model/extension_weights.hdf5")
    return extension_model

@app.route('/Predict', methods=['GET', 'POST'])
def predictView():
    return render_template('Predict.html', msg='')

@app.route('/index', methods=['GET', 'POST'])
def index():
    return render_template('index.html', msg='')

@app.route('/UserLogin', methods=['GET', 'POST'])
def UserLogin():
    return render_template('UserLogin.html', msg='')

@app.route('/UserLoginAction', methods=['GET', 'POST'])
def UserLoginAction():
    if request.method == 'POST' and 't1' in request.form and 't2' in request.form:
        user = request.form['t1']
        password = request.form['t2']
        if user == "admin" and password == "admin":
            return render_template('UserScreen.html', msg="<font size=3 color=blue>Welcome "+user+"</font>")
        else:
            return render_template('UserLogin.html', msg="<font size=3 color=red>Invalid login details</font>")

@app.route('/Logout')
def Logout():
    return render_template('index.html', msg='')

@app.route('/PredictAction', methods=['GET', 'POST'])
def PredictAction():
    if request.method == 'POST':
        global labels, bert_model
        extension_model = getModel()
        testData = pd.read_csv("Dataset/testData.csv")#loading test data
        testData = testData['Review'].ravel()
        vector = bert_model.encode(testData,convert_to_tensor=True)#applying bert model
        vector = vector.numpy()
        vector = np.reshape(vector, (vector.shape[0], 16, 16, 3))#reshape data as per propose model
        predict = extension_model.predict(vector)#applying extension model to predict sentiments
        predict = np.argmax(predict, axis=1)
        output = '<table border=1 align=center width=100%><tr>'
        output += '<th><font size="3" color="black">Task Data</font></th>'
        output += '<th><font size="3" color="blue">Sentiment Classification</font></th></tr>'
        for i in range(len(predict)):
            output += "<tr>"
            output += '<td><font size="3" color="black">'+testData[i]+'</font></td>'
            output += '<td><font size="4" color="blue">'+labels[predict[i]]+'</font></td></tr>'  
        output += "</table><br/><br/><br/><br/>"             
        return render_template('UserScreen.html', msg=output)

if __name__ == '__main__':
    app.run()    
