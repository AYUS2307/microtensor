import numpy as np
from tensor import Tensor
from nn import Module, Conv2D, ReLU, Linear, MultiHeadAttention
from optim import Adam

def generate_data(num_samples=100):
    x = []
    y = []
    for _ in range(num_samples):
        img = np.zeros((1, 8, 8))
        label = np.random.randint(0, 2)
        if label == 0:
            # Vertical bar in the center
            img[0, :, 3:5] = 1.0
        else:
            # Horizontal bar in the center
            img[0, 3:5, :] = 1.0
            
        # Add random noise
        img += np.random.randn(1, 8, 8) * 0.1
        x.append(img)
        # One-hot target label
        target = [1.0, 0.0] if label == 0 else [0.0, 1.0]
        y.append(target)
        
    return np.array(x, dtype=np.float32), np.array(y, dtype=np.float32)

class SimpleClassifier(Module):
    def __init__(self):
        super().__init__()
        # Input channel=1, output channels=4, kernel_size=3, padding=1
        self.conv = Conv2D(1, 4, kernel_size=3, padding=1)
        self.relu = ReLU()
        # Attention d_model=4, heads=2
        self.attn = MultiHeadAttention(d_model=4, n_heads=2)
        self.fc = Linear(4, 2)
        
    def forward(self, x):
        B = x.shape[0]
        h = self.relu.forward(self.conv.forward(x))  # (B, 4, 8, 8)
        # Transpose and reshape to (B, 64, 4) for self-attention
        h = h.transpose(0, 2, 3, 1).reshape(B, 64, 4)
        h = self.attn.forward(h)                     # (B, 64, 4)
        # Mean pool over spatial dimension to get shape (B, 4)
        h = h.mean(axis=1)
        out = self.fc.forward(h)
        return out

def train():
    np.random.seed(42)
    print("Generating synthetic visual dataset...")
    x_train, y_train = generate_data(120)
    
    model = SimpleClassifier()
    optimizer = Adam(model.parameters(), lr=0.01)
    
    batch_size = 20
    epochs = 40
    num_batches = len(x_train) // batch_size
    
    print("Training CNN + Self-Attention model on custom autograd backend...")
    for epoch in range(epochs):
        epoch_loss = 0.0
        # Shuffle dataset
        indices = np.random.permutation(len(x_train))
        x_shuffled = x_train[indices]
        y_shuffled = y_train[indices]
        
        for b in range(num_batches):
            x_batch = x_shuffled[b * batch_size : (b + 1) * batch_size]
            y_batch = y_shuffled[b * batch_size : (b + 1) * batch_size]
            
            x_tensor = Tensor(x_batch, requires_grad=False)
            y_tensor = Tensor(y_batch, requires_grad=False)
            
            # Forward
            out = model.forward(x_tensor)
            probs = out.softmax(axis=-1)
            
            # Mean Squared Error Loss on probabilities
            diff = probs - y_tensor
            loss = (diff * diff).mean()
            
            # Backward & Optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.data.item()
            
        epoch_loss /= num_batches
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:02d}/{epochs} | Loss: {epoch_loss:.5f}")
            
    print("Training finished! Final loss converged to: {:.5f}".format(epoch_loss))
    assert epoch_loss < 0.1, "Error: training did not converge below threshold!"

if __name__ == "__main__":
    train()
