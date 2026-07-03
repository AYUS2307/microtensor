import numpy as np
from tensor import Tensor

class Diffusion:
    def __init__(self, steps=100, beta_start=1e-4, beta_end=0.02, schedule='linear'):
        self.steps = steps
        if schedule == 'linear':
            self.beta = np.linspace(beta_start, beta_end, steps)
        elif schedule == 'cosine':
            s = 0.008
            timesteps = np.arange(steps + 1) / steps
            alphas_cumprod = np.cos((timesteps + s) / (1 + s) * np.pi / 2) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            self.beta = np.clip(betas, a_min=0, a_max=0.999)
        else:
            raise ValueError(f"Unknown schedule: {schedule}")
            
        self.alpha = 1.0 - self.beta
        self.alpha_cumprod = np.cumprod(self.alpha)
        self.alpha_cumprod_prev = np.append(1.0, self.alpha_cumprod[:-1])
        
        # Calculations for forward process q(x_t | x_0)
        self.sqrt_alpha_cumprod = np.sqrt(self.alpha_cumprod)
        self.sqrt_one_minus_alpha_cumprod = np.sqrt(1.0 - self.alpha_cumprod)
        
        # Calculations for reverse process posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = self.beta * (1.0 - self.alpha_cumprod_prev) / (1.0 - self.alpha_cumprod)
        
    def q_sample(self, x_0, t, noise=None):
        """
        Forward process: Sample x_t at time t given initial x_0 and random noise.
        x_0 shape: (B, C, H, W)
        t shape: (B,)
        """
        if noise is None:
            noise = np.random.randn(*x_0.shape)
            
        # Reshape coefficients for proper broadcasting
        sqrt_alpha_cumprod_t = self.sqrt_alpha_cumprod[t].reshape(-1, 1, 1, 1)
        sqrt_one_minus_alpha_cumprod_t = self.sqrt_one_minus_alpha_cumprod[t].reshape(-1, 1, 1, 1)
        
        x_t = sqrt_alpha_cumprod_t * x_0 + sqrt_one_minus_alpha_cumprod_t * noise
        return x_t, noise
        
    def p_sample(self, model, x_t, t_idx):
        """
        Reverse process: Sample x_{t-1} given x_t by predicting noise with the model.
        x_t: Tensor of shape (B, C, H, W)
        t_idx: scalar integer representing the current timestep index
        """
        # Create a batched time tensor for conditioning
        B = x_t.shape[0]
        t_tensor = Tensor(np.full((B, 1), t_idx, dtype=np.float32), requires_grad=False)
        
        # Predict noise using the model
        pred_noise = model.forward(x_t, t_tensor)
        
        # Pull parameters for update calculations
        beta_t = self.beta[t_idx].reshape(-1, 1, 1, 1)
        sqrt_one_minus_alpha_cumprod_t = self.sqrt_one_minus_alpha_cumprod[t_idx].reshape(-1, 1, 1, 1)
        alpha_t = self.alpha[t_idx].reshape(-1, 1, 1, 1)
        
        # Compute posterior mean
        mean = (1.0 / np.sqrt(alpha_t)) * (x_t.data - (beta_t / sqrt_one_minus_alpha_cumprod_t) * pred_noise.data)
        
        if t_idx == 0:
            return mean
        else:
            variance = self.posterior_variance[t_idx].reshape(-1, 1, 1, 1)
            noise = np.random.randn(*x_t.shape)
            return mean + np.sqrt(variance) * noise
