import numpy as np
from tensor import Tensor
from nn import MultiHeadAttention, Linear, Conv2D

def numerical_gradient(f, x, eps=1e-5):
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=['multi_index'], op_flags=['readwrite'])
    while not it.finished:
        idx = it.multi_index
        old_val = x[idx]
        
        x[idx] = old_val + eps
        pos = f(x)
        
        x[idx] = old_val - eps
        neg = f(x)
        
        x[idx] = old_val  # Restore
        
        grad[idx] = (pos - neg) / (2 * eps)
        it.iternext()
    return grad

def check_gradient(name, f, x_data, eps=1e-5, tol=1e-5):
    # Calculate analytical gradient
    x = Tensor(x_data, requires_grad=True)
    out = f(x)
    out.backward()
    grad_analytical = x.grad.copy()
    
    # Calculate numerical gradient
    def f_numpy(val):
        x_temp = Tensor(val, requires_grad=False)
        return float(f(x_temp).data.item())
        
    grad_numerical = numerical_gradient(f_numpy, x_data.copy(), eps)
    
    # Compute maximum absolute difference
    diff = np.max(np.abs(grad_analytical - grad_numerical))
    print(f"[{name}] Max absolute difference: {diff:.2e}")
    assert diff < tol, f"{name} gradient check failed! Diff: {diff:.2e}"

def test_basic_ops():
    x_data = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    y_data = np.array([[0.5, 1.5], [2.5, 3.5]], dtype=np.float64)
    
    # Add
    check_gradient("Add", lambda x: (x + Tensor(y_data)).sum(), x_data)
    # Sub
    check_gradient("Sub", lambda x: (x - Tensor(y_data)).sum(), x_data)
    # Mul
    check_gradient("Mul", lambda x: (x * Tensor(y_data)).sum(), x_data)
    # MatMul
    check_gradient("MatMul", lambda x: (x @ Tensor(y_data)).sum(), x_data)
    # Mean
    check_gradient("Mean", lambda x: x.mean(), x_data)
    # ReLU
    check_gradient("ReLU", lambda x: x.relu().sum(), x_data)
    # Softmax
    check_gradient("Softmax", lambda x: x.softmax(axis=-1).sum(), x_data)

def test_conv_gradients():
    x_data = np.random.randn(2, 3, 5, 5).astype(np.float64)
    w_data = np.random.randn(2, 3, 3, 3).astype(np.float64)
    b_data = np.random.randn(2).astype(np.float64)
    
    # Check wrt x
    def f_x(x):
        w = Tensor(w_data, requires_grad=False)
        b = Tensor(b_data, requires_grad=False)
        return x.conv2d(w, b, stride=1, padding=1).sum()
    check_gradient("Conv2D_dx", f_x, x_data)
    
    # Check wrt w
    def f_w(w):
        x = Tensor(x_data, requires_grad=False)
        b = Tensor(b_data, requires_grad=False)
        return x.conv2d(w, b, stride=1, padding=1).sum()
    check_gradient("Conv2D_dw", f_w, w_data)
    
    # Check wrt b
    def f_b(b):
        x = Tensor(x_data, requires_grad=False)
        w = Tensor(w_data, requires_grad=False)
        return x.conv2d(w, b, stride=1, padding=1).sum()
    check_gradient("Conv2D_db", f_b, b_data)

def test_attention_gradients():
    # Input shape: (B, T, D_model)
    x_data = np.random.randn(2, 3, 4).astype(np.float64)
    mha = MultiHeadAttention(d_model=4, n_heads=2)
    
    # Freeze weights for input checking
    for p in mha.parameters():
        p.requires_grad = False
        
    def f_x(x):
        return mha.forward(x).sum()
        
    check_gradient("MultiHeadAttention_dx", f_x, x_data, tol=1e-4)

if __name__ == "__main__":
    print("Starting gradient checking suite...")
    test_basic_ops()
    test_conv_gradients()
    test_attention_gradients()
    print("All gradient checks passed successfully! Analytical derivatives verified within tolerance.")
