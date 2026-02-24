from keras.layers import *
from keras.models import *
from keras import backend as K

#defining QuantumSelfAttention layer
class QuantumCircuit(Layer):
    def __init__(self, return_sequences=True, name=None, **kwargs):
        super(QuantumCircuit,self).__init__(name=name)
        self.return_sequences = return_sequences
        super(QuantumCircuit, self).__init__(**kwargs)

    def build(self, input_shape):

        self.W=self.add_weight(name="not_weight", shape=(input_shape[-1],1),
                               initializer="normal")
        self.b=self.add_weight(name="not_bias", shape=(input_shape[1],1),
                               initializer="zeros")

        super(QuantumCircuit,self).build(input_shape)

    def call(self, cnot):

        e = K.tanh(K.dot(cnot,self.W)+self.b)
        a = K.softmax(e, axis=1)
        output = cnot*a

        if self.return_sequences:
            return output

        return K.sum(output, axis=1)
