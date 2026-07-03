import numpy as np
from tensor import Tensor

class Parameter(Tensor):
    def __init__(self, data):
        super().__init__(data, requires_grad=True)

class Module:
    def __init__(self):
        self._modules = {}
        self._parameters = {}
        
    def __setattr__(self, name, value):
        if isinstance(value, Parameter):
            self._parameters[name] = value
        elif isinstance(value, Module):
            self._modules[name] = value
        super().__setattr__(name, value)
        
    def parameters(self):
        params = list(self._parameters.values())
        for m in self._modules.values():
            params.extend(m.parameters())
        return params

class Linear(Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        # Kaiming Normal initialization
        limit = np.sqrt(2.0 / in_features)
        w = np.random.randn(in_features, out_features) * limit
        self.weight = Parameter(w)
        
        if bias:
            b = np.zeros(out_features)
            self.bias = Parameter(b)
        else:
            self.bias = None
            
    def forward(self, x):
        out = x @ self.weight
        if self.bias is not None:
            out = out + self.bias
        return out

class Conv2D(Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=1, bias=True):
        super().__init__()
        self.stride = stride
        self.padding = padding
        
        if isinstance(kernel_size, int):
            kh = kw = kernel_size
        else:
            kh, kw = kernel_size
            
        # Kaiming Normal initialization
        limit = np.sqrt(2.0 / (in_channels * kh * kw))
        w = np.random.randn(out_channels, in_channels, kh, kw) * limit
        self.weight = Parameter(w)
        
        if bias:
            b = np.zeros(out_channels)
            self.bias = Parameter(b)
        else:
            self.bias = None
            
    def forward(self, x):
        return x.conv2d(self.weight, self.bias, self.stride, self.padding)

class ReLU(Module):
    def forward(self, x):
        return x.relu()

class Softmax(Module):
    def __init__(self, axis=-1):
        super().__init__()
        self.axis = axis
        
    def forward(self, x):
        return x.softmax(axis=self.axis)

class MultiHeadAttention(Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.q_proj = Linear(d_model, d_model)
        self.k_proj = Linear(d_model, d_model)
        self.v_proj = Linear(d_model, d_model)
        self.out_proj = Linear(d_model, d_model)
        
    def forward(self, x):
        # Input shape: (B, T, D_model)
        B, T, _ = x.shape
        
        Q = self.q_proj.forward(x)
        K = self.k_proj.forward(x)
        V = self.v_proj.forward(x)
        
        # Reshape & transpose: (B, n_heads, T, d_k)
        Q = Q.reshape(B, T, self.n_heads, self.d_k).transpose(0, 2, 1, 3)
        K = K.reshape(B, T, self.n_heads, self.d_k).transpose(0, 2, 1, 3)
        V = V.reshape(B, T, self.n_heads, self.d_k).transpose(0, 2, 1, 3)
        
        # Scale scores
        scale = 1.0 / np.sqrt(self.d_k)
        scores = (Q @ K.transpose(0, 1, 3, 2)) * scale
        
        # Softmax over last dimension
        attn_weights = scores.softmax(axis=-1)
        
        # Multiply weights by Values
        context = attn_weights @ V
        
        # Reshape and project back: (B, T, D_model)
        context = context.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
        out = self.out_proj.forward(context)
        return out
