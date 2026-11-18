import logging
import os
from functools import lru_cache
from pathlib import Path
from threading import Lock

import torch
from fastapi import APIRouter, HTTPException, Query, Response

from .models import DiffusionUNet, EnergyModel
from .sampling import sample_diffusion, sample_energy, image_grid_png

router=APIRouter(tags=["Assignment 4 - CIFAR-10 generators"])
ROOT=Path(__file__).resolve().parent.parent
_lock=Lock()


def checkpoint_path(kind):
    return Path(os.environ.get(f"{kind.upper()}_MODEL_PATH",str(ROOT/"models"/kind/"cifar10.pt"))).expanduser().resolve()


@lru_cache(maxsize=2)
def load_model(kind,path):
    checkpoint=torch.load(path,map_location="cpu",weights_only=True)
    if checkpoint.get("model_type") != kind or checkpoint.get("image_shape") != [3,32,32]:
        raise ValueError("Checkpoint does not match the requested model")
    model=DiffusionUNet() if kind == "diffusion" else EnergyModel()
    model.load_state_dict(checkpoint["state_dict"],strict=True)
    model.eval().requires_grad_(False)
    return model,checkpoint


def generate(kind,num_samples,seed,steps=200):
    try:
        with _lock:
            model,metadata=load_model(kind,str(checkpoint_path(kind)))
            if kind == "diffusion":
                samples=sample_diffusion(model,num_samples,steps=metadata["diffusion_steps"],seed=seed)
            else:
                # Do not wrap this in inference_mode: Langevin sampling needs grad_x.
                samples=sample_energy(model,num_samples,steps=steps,seed=seed,
                                      step_size=metadata["energy_step_size"],noise_std=metadata["energy_noise_std"])
            return Response(content=image_grid_png(samples),media_type="image/png",headers={"Cache-Control":"no-store"})
    except FileNotFoundError:
        raise HTTPException(503,f"Missing {kind} weights. Run: python -m generative_assignment.train --model {kind}")
    except Exception as exc:
        logging.getLogger(__name__).exception("%s generation failed",kind)
        raise HTTPException(503,f"{kind} model could not load or generate images") from exc


@router.get("/diffusion/generate",response_class=Response,responses={200:{"content":{"image/png":{}}}})
def diffusion_generate(num_samples:int=Query(4,ge=1,le=16),seed:int=Query(42,ge=0,le=2147483647)):
    """Sample CIFAR-10-style RGB images with a trained 100-step DDPM."""
    return generate("diffusion",num_samples,seed)


@router.get("/energy/generate",response_class=Response,responses={200:{"content":{"image/png":{}}}})
def energy_generate(num_samples:int=Query(4,ge=1,le=16),seed:int=Query(42,ge=0,le=2147483647),
                    steps:int=Query(200,ge=1,le=500)):
    """Generate RGB samples from fresh noise using finite-step Langevin sampling."""
    return generate("energy",num_samples,seed,steps)


@router.get("/diffusion/health")
def diffusion_health():
    return {"checkpoint_exists":checkpoint_path("diffusion").is_file(),"image_shape":[3,32,32],"conditional":False}


@router.get("/energy/health")
def energy_health():
    return {"checkpoint_exists":checkpoint_path("energy").is_file(),"image_shape":[3,32,32],"conditional":False}
