import math
from io import BytesIO

import torch
from PIL import Image
from torchvision.utils import make_grid


def cosine_schedule(steps=100):
    points = torch.linspace(0,steps,steps+1,dtype=torch.float64)
    cumulative = torch.cos(((points / steps + 0.008) / 1.008) * math.pi / 2).square()
    cumulative = cumulative / cumulative[0]
    beta = (1-cumulative[1:] / cumulative[:-1]).clamp(0.0001,0.999).float()
    alpha = 1-beta
    return beta, alpha, torch.cumprod(alpha,dim=0)


def random_tensor(shape, device, *, rng=None, uniform=False):
    # Local CPU RNG gives a repeatable seed without changing global RNG state.
    if rng is None:
        return torch.rand(shape,device=device) if uniform else torch.randn(shape,device=device)
    fn = torch.rand if uniform else torch.randn
    return fn(shape,generator=rng).to(device)


@torch.no_grad()
def sample_diffusion(model, count=4, *, steps=100, seed=42):
    if count < 1 or steps < 2:
        raise ValueError("Positive count and at least two diffusion steps required")
    device = next(model.parameters()).device
    rng = torch.Generator().manual_seed(seed)
    beta, alpha, abar = [v.to(device) for v in cosine_schedule(steps)]
    x = random_tensor((count,3,32,32),device,rng=rng)
    previous_mode = model.training
    model.eval()
    try:
        for index in reversed(range(steps)):
            times = torch.full((count,),index,device=device,dtype=torch.long)
            predicted_noise = model(x,times)
            x0 = ((x-(1-abar[index]).sqrt()*predicted_noise) / abar[index].sqrt()).clamp(-1,1)
            abar_prev = abar[index-1] if index > 0 else torch.ones((),device=device)
            # Exact DDPM posterior mean using the clipped x0 prediction.
            mean = (abar_prev.sqrt()*beta[index]/(1-abar[index]))*x0
            mean += (alpha[index].sqrt()*(1-abar_prev)/(1-abar[index]))*x
            if index > 0:
                variance = beta[index]*(1-abar_prev)/(1-abar[index])
                x = mean + variance.sqrt()*random_tensor(x.shape,device,rng=rng)
            else:
                x = mean
        return x.clamp(-1,1).detach()
    finally:
        model.train(previous_mode)


def langevin(model, initial, *, steps=20, step_size=10.0, noise_std=0.005, rng=None):
    """Finite-step, clipped Langevin-style sampling; no claim of exact equilibrium.

    x <- clip(x - step_size * clip(grad_x E, -0.03, 0.03) + noise_std*z).
    Noise/step size are tuned independently (a short-run, low-temperature sampler).
    autograd.grad targets x only; model parameter gradients are not accumulated.
    """
    if steps < 1 or step_size <= 0 or noise_std < 0:
        raise ValueError("Invalid sampling parameters")
    x = initial.detach().clone()
    previous_mode = model.training
    model.eval()
    try:
        with torch.enable_grad():
            for _ in range(steps):
                x = x.detach().requires_grad_(True)
                gradient, = torch.autograd.grad(model(x).sum(),x)
                with torch.no_grad():
                    noise = random_tensor(x.shape,x.device,rng=rng)*noise_std
                    x = (x-step_size*gradient.clamp(-0.03,0.03)+noise).clamp(-1,1)
        return x.detach()
    finally:
        model.train(previous_mode)


def sample_energy(model, count=4, *, steps=200, seed=42, step_size=10.0, noise_std=0.005):
    if count < 1:
        raise ValueError("count must be positive")
    device = next(model.parameters()).device
    rng = torch.Generator().manual_seed(seed)
    initial = random_tensor((count,3,32,32),device,rng=rng,uniform=True)*2-1
    return langevin(model,initial,steps=steps,step_size=step_size,noise_std=noise_std,rng=rng)


def image_grid_png(samples, columns=4, scale=4):
    images = ((samples.detach().cpu()+1)/2).clamp(0,1)
    grid = make_grid(images,nrow=min(columns,len(images)),padding=2)
    pixels = (grid.permute(1,2,0)*255).round().to(torch.uint8).numpy()
    image = Image.fromarray(pixels)
    image = image.resize((image.width*scale,image.height*scale),Image.Resampling.NEAREST)
    output = BytesIO()
    image.save(output,format="PNG")
    return output.getvalue()
