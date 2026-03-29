import numpy as np
import random
from collections import deque

class NeuralNetwork:
    def __init__(self, input_size=7, hidden_size=256, output_size=3):
        # Bigger brain this time
        self.W1 = np.random.randn(input_size, hidden_size) * 0.1
        self.b1 = np.zeros(hidden_size)
        self.W2 = np.random.randn(hidden_size, output_size) * 0.1
        self.b2 = np.zeros(output_size)

        # Memory bank — stores last 100,000 experiences
        self.memory = deque(maxlen=100000)
        self.batch_size = 64
        self.gamma = 0.95      # how much to value future rewards
        self.lr    = 0.001     # learning rate

    def relu(self, x):
        return np.maximum(0, x)

    def forward(self, x):
        self.z1 = np.dot(x, self.W1) + self.b1
        self.a1 = self.relu(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        return self.z2

    def predict(self, state):
        output = self.forward(state)
        return np.argmax(output)

    def remember(self, state, action, reward, next_state, done):
        # Store experience in memory
        self.memory.append((state, action, reward, next_state, done))

    def replay(self):
        # Need enough memories first
        if len(self.memory) < self.batch_size:
            return

        # Pick random batch from memory
        batch = random.sample(self.memory, self.batch_size)

        for state, action, reward, next_state, done in batch:
            # What reward do we expect?
            if done:
                target = reward
            else:
                target = reward + self.gamma * np.max(self.forward(next_state))

            # What did we predict?
            current_q = self.forward(state)
            target_q  = current_q.copy()
            target_q[action] = target

            # Backpropagation
            loss = target_q - current_q

            dW2 = np.outer(self.a1, loss)
            db2 = loss
            delta1 = np.dot(loss, self.W2.T) * (self.z1 > 0)
            dW1 = np.outer(state, delta1)
            db1 = delta1

            self.W2 += self.lr * dW2
            self.b2 += self.lr * db2
            self.W1 += self.lr * dW1
            self.b1 += self.lr * db1