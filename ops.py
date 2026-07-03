import numpy as np
from utils import im2col_indices, col2im_indices

class Op:
    def forward(self, *args):
        raise NotImplementedError
    def backward(self, grad_output):
        raise NotImplementedError

class Add(Op):
    def forward(self, x, y):
        return x + y
        
    def backward(self, grad_output):
        return grad_output, grad_output

class Sub(Op):
    def forward(self, x, y):
        return x - y
        
    def backward(self, grad_output):
        return grad_output, -grad_output

class Mul(Op):
    def forward(self, x, y):
        self.x = x
        self.y = y
        return x * y
        
    def backward(self, grad_output):
        return grad_output * self.y, grad_output * self.x

class MatMul(Op):
    def forward(self, x, y):
        self.x = x
        self.y = y
        return x @ y
        
    def backward(self, grad_output):
        # dx = grad @ y^T, dy = x^T @ grad
        # Supports batch dimensions using np.swapaxes
        return (grad_output @ np.swapaxes(self.y, -1, -2), 
                np.swapaxes(self.x, -1, -2) @ grad_output)

class Sum(Op):
    def forward(self, x, axis=None, keepdims=False):
        self.x_shape = x.shape
        self.axis = axis
        self.keepdims = keepdims
        return x.sum(axis=axis, keepdims=keepdims)
        
    def backward(self, grad_output):
        if not self.keepdims and self.axis is not None:
            axes = [self.axis] if isinstance(self.axis, int) else self.axis
            shape = list(self.x_shape)
            for ax in axes:
                shape[ax] = 1
            grad_output = grad_output.reshape(shape)
        return np.broadcast_to(grad_output, self.x_shape)

class Mean(Op):
    def forward(self, x, axis=None, keepdims=False):
        self.x_shape = x.shape
        self.axis = axis
        self.keepdims = keepdims
        return x.mean(axis=axis, keepdims=keepdims)
        
    def backward(self, grad_output):
        if not self.keepdims and self.axis is not None:
            axes = [self.axis] if isinstance(self.axis, int) else self.axis
            shape = list(self.x_shape)
            for ax in axes:
                shape[ax] = 1
            grad_output = grad_output.reshape(shape)
        numel = np.prod(self.x_shape) / np.prod(grad_output.shape)
        return np.broadcast_to(grad_output / numel, self.x_shape)

class Transpose(Op):
    def forward(self, x, axes=None):
        self.axes = axes
        return x.transpose(axes)
        
    def backward(self, grad_output):
        if self.axes is None:
            return grad_output.transpose()
        inv_axes = np.argsort(self.axes)
        return grad_output.transpose(inv_axes)

class Reshape(Op):
    def forward(self, x, shape):
        self.x_shape = x.shape
        return x.reshape(shape)
        
    def backward(self, grad_output):
        return grad_output.reshape(self.x_shape)

class ReLU(Op):
    def forward(self, x):
        self.x = x
        return np.maximum(x, 0)
        
    def backward(self, grad_output):
        return grad_output * (self.x > 0)

class Softmax(Op):
    def forward(self, x, axis=-1):
        self.axis = axis
        exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
        self.out = exp_x / np.sum(exp_x, axis=axis, keepdims=True)
        return self.out
        
    def backward(self, grad_output):
        return self.out * (grad_output - np.sum(grad_output * self.out, axis=self.axis, keepdims=True))

class Conv2D(Op):
    def forward(self, x, w, b=None, stride=1, padding=1):
        self.x_shape = x.shape
        self.w_shape = w.shape
        self.stride = stride
        self.padding = padding
        self.has_bias = b is not None
        
        # Extract shapes
        N, C, H, W = x.shape
        C_out, C_in, kh, kw = w.shape
        
        # Flatten image regions
        self.x_col = im2col_indices(x, kh, kw, padding, stride)
        self.w_row = w.reshape(C_out, -1)
        
        out = self.w_row @ self.x_col
        if self.has_bias:
            out += b.reshape(-1, 1)
            
        # Reshape output
        H_out = int((H + 2 * padding - kh) / stride + 1)
        W_out = int((W + 2 * padding - kw) / stride + 1)
        
        out = out.reshape(C_out, H_out, W_out, N)
        out = out.transpose(3, 0, 1, 2)
        return out
        
    def backward(self, grad_output):
        # grad_output shape is (N, C_out, H_out, W_out)
        N, C, H, W = self.x_shape
        C_out, C_in, kh, kw = self.w_shape
        
        # Reshape grad for matrix multiply
        grad_flat = grad_output.transpose(1, 2, 3, 0).reshape(C_out, -1)
        
        # dW
        dw = grad_flat @ self.x_col.T
        dw = dw.reshape(self.w_shape)
        
        # dX
        dx_col = self.w_row.T @ grad_flat
        dx = col2im_indices(dx_col, self.x_shape, kh, kw, self.padding, self.stride)
        
        if self.has_bias:
            db = grad_flat.sum(axis=1)
            return dx, dw, db
        return dx, dw
