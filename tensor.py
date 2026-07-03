import numpy as np
from ops import (
    Add, Sub, Mul, MatMul, Sum, Mean, Transpose, Reshape, ReLU, Softmax, Conv2D
)

def ensure_tensor(val):
    if isinstance(val, Tensor):
        return val
    return Tensor(val, requires_grad=False)

def sum_to_shape(grad, target_shape):
    if grad.shape == target_shape:
        return grad
    
    num_dims_added = len(grad.shape) - len(target_shape)
    expanded_target_shape = (1,) * num_dims_added + target_shape
    
    axes_to_sum = []
    for i, (g_dim, t_dim) in enumerate(zip(grad.shape, expanded_target_shape)):
        if g_dim != t_dim:
            if t_dim == 1:
                axes_to_sum.append(i)
            else:
                raise ValueError(f"Cannot sum shape {grad.shape} to {target_shape}")
                
    if axes_to_sum:
        grad = grad.sum(axis=tuple(axes_to_sum), keepdims=True)
        
    if num_dims_added > 0:
        grad = grad.squeeze(axis=tuple(range(num_dims_added)))
        
    return grad

class Tensor:
    def __init__(self, data, requires_grad=False):
        self.data = np.asarray(data, dtype=getattr(data, 'dtype', np.float32))
        self.requires_grad = requires_grad
        self.grad = None
        self._creator = None
        self._inputs = []
        
    @property
    def shape(self):
        return self.data.shape
        
    @property
    def dtype(self):
        return self.data.dtype
        
    @property
    def ndim(self):
        return self.data.ndim
        
    @property
    def T(self):
        return self.transpose()
        
    def backward(self):
        if not self.requires_grad:
            return
            
        visited = set()
        topo = []
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for parent in v._inputs:
                    build_topo(parent)
                topo.append(v)
                
        build_topo(self)
        
        self.grad = np.ones_like(self.data, dtype=self.data.dtype)
        
        for v in reversed(topo):
            if v._creator is not None:
                assert v.grad is not None
                grads = v._creator.backward(v.grad)
                if not isinstance(grads, tuple):
                    grads = (grads,)
                for parent, grad in zip(v._inputs, grads):
                    if parent.requires_grad:
                        if parent.grad is None:
                            parent.grad = np.zeros_like(parent.data, dtype=parent.data.dtype)
                        parent.grad += sum_to_shape(grad, parent.shape)
                        
    # Mathematical Operations
    def __add__(self, other):
        other = ensure_tensor(other)
        op = Add()
        out = Tensor(op.forward(self.data, other.data), requires_grad=(self.requires_grad or other.requires_grad))
        if out.requires_grad:
            out._creator = op
            out._inputs = [self, other]
        return out
        
    def __radd__(self, other):
        return ensure_tensor(other) + self
        
    def __sub__(self, other):
        other = ensure_tensor(other)
        op = Sub()
        out = Tensor(op.forward(self.data, other.data), requires_grad=(self.requires_grad or other.requires_grad))
        if out.requires_grad:
            out._creator = op
            out._inputs = [self, other]
        return out
        
    def __rsub__(self, other):
        return ensure_tensor(other) - self
        
    def __mul__(self, other):
        other = ensure_tensor(other)
        op = Mul()
        out = Tensor(op.forward(self.data, other.data), requires_grad=(self.requires_grad or other.requires_grad))
        if out.requires_grad:
            out._creator = op
            out._inputs = [self, other]
        return out
        
    def __rmul__(self, other):
        return ensure_tensor(other) * self
        
    def __matmul__(self, other):
        other = ensure_tensor(other)
        op = MatMul()
        out = Tensor(op.forward(self.data, other.data), requires_grad=(self.requires_grad or other.requires_grad))
        if out.requires_grad:
            out._creator = op
            out._inputs = [self, other]
        return out
        
    def __neg__(self):
        return self * -1.0
        
    def sum(self, axis=None, keepdims=False):
        op = Sum()
        out = Tensor(op.forward(self.data, axis, keepdims), requires_grad=self.requires_grad)
        if out.requires_grad:
            out._creator = op
            out._inputs = [self]
        return out
        
    def mean(self, axis=None, keepdims=False):
        op = Mean()
        out = Tensor(op.forward(self.data, axis, keepdims), requires_grad=self.requires_grad)
        if out.requires_grad:
            out._creator = op
            out._inputs = [self]
        return out
        
    def transpose(self, *axes):
        if len(axes) == 1 and isinstance(axes[0], (list, tuple)):
            axes = axes[0]
        elif len(axes) == 0:
            axes = None
        op = Transpose()
        out = Tensor(op.forward(self.data, axes), requires_grad=self.requires_grad)
        if out.requires_grad:
            out._creator = op
            out._inputs = [self]
        return out
        
    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = shape[0]
        op = Reshape()
        out = Tensor(op.forward(self.data, shape), requires_grad=self.requires_grad)
        if out.requires_grad:
            out._creator = op
            out._inputs = [self]
        return out
        
    def relu(self):
        op = ReLU()
        out = Tensor(op.forward(self.data), requires_grad=self.requires_grad)
        if out.requires_grad:
            out._creator = op
            out._inputs = [self]
        return out
        
    def softmax(self, axis=-1):
        op = Softmax()
        out = Tensor(op.forward(self.data, axis), requires_grad=self.requires_grad)
        if out.requires_grad:
            out._creator = op
            out._inputs = [self]
        return out
        
    def conv2d(self, weight, bias=None, stride=1, padding=1):
        op = Conv2D()
        b_data = bias.data if bias is not None else None
        out = Tensor(op.forward(self.data, weight.data, b_data, stride, padding), 
                     requires_grad=(self.requires_grad or weight.requires_grad or (bias.requires_grad if bias is not None else False)))
        if out.requires_grad:
            out._creator = op
            out._inputs = [self, weight]
            if bias is not None:
                out._inputs.append(bias)
        return out
        
    def __repr__(self):
        return f"Tensor({self.data.tolist()}, requires_grad={self.requires_grad})"
