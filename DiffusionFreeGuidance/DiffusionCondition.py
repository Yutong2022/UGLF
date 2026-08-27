
import torch
import torch.nn as nn
import torch.nn.functional as F


def extractMultiCard(v, t, x_shape):
    """
    Extract coefficients at specified timesteps, then reshape to
    [batch_size, 1, 1, 1, ...] for broadcasting.
    """
    out = torch.gather(v, index=t, dim=0).float()
    return out.view([t.shape[0]] + [1] * (len(x_shape) - 1))


class GaussianDiffusionTrainerMultiCard(nn.Module):
    def __init__(self, model, beta_1, beta_T, T):
        super().__init__()

        self.model = model
        self.T = T

        self.register_buffer(
            'betas', torch.linspace(beta_1, beta_T, T).double())
        alphas = 1. - self.betas
        alphas_bar = torch.cumprod(alphas, dim=0)

        self.register_buffer(
            'sqrt_alphas_bar', torch.sqrt(alphas_bar))
        self.register_buffer(
            'sqrt_one_minus_alphas_bar', torch.sqrt(1. - alphas_bar))

    def forward(self, x_0, labels):
        t = torch.randint(self.T, size=(x_0.shape[0], )).cuda()
        noise = torch.randn_like(x_0)
        x_t = extractMultiCard(self.sqrt_alphas_bar, t, x_0.shape) * x_0 + \
              extractMultiCard(self.sqrt_one_minus_alphas_bar, t, x_0.shape) * noise
        loss = F.mse_loss(self.model(x_t, t, labels), noise, reduction='none')
        return loss
