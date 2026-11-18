"""Offline checks: uv run --extra test python verify_assignment4.py"""
import os
import tempfile
from io import BytesIO
from pathlib import Path

import torch
from torch import nn
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from generative_assignment.models import DiffusionUNet, EnergyModel, SinusoidalTimeEmbedding
from generative_assignment.sampling import cosine_schedule, langevin, sample_diffusion, sample_energy
from generative_assignment.api import router, load_model


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    embedding=SinusoidalTimeEmbedding(8)(torch.tensor([1]))[0]
    expected=torch.tensor([0.84147098,0.54030231,0.09983342,0.99500417,0.00999983,0.99995,0.001,0.9999995])
    torch.testing.assert_close(embedding,expected)
    beta,alpha,abar=cosine_schedule()
    assert (beta>0).all() and (beta<1).all() and (abar[1:]<abar[:-1]).all()
    assert abar[-1] < 0.00001
    torch.testing.assert_close(abar,alpha.cumprod(0))
    diffusion=DiffusionUNet()
    x=torch.randn(2,3,32,32)
    t=torch.tensor([1,90])
    before=diffusion.output.weight.detach().clone()
    optimizer=torch.optim.Adam(diffusion.parameters(),lr=0.001)
    noise=torch.randn_like(x)
    a=abar[t,None,None,None]
    prediction=diffusion(a.sqrt()*x+(1-a).sqrt()*noise,t)
    assert prediction.shape==x.shape
    nn.functional.mse_loss(prediction,noise).backward()
    optimizer.step()
    assert not torch.equal(before,diffusion.output.weight)
    one=sample_diffusion(diffusion,2,steps=5,seed=4)
    torch.testing.assert_close(one,sample_diffusion(diffusion,2,steps=5,seed=4))
    assert one.shape==x.shape and torch.isfinite(one).all() and one.abs().max()<=1

    class Quadratic(nn.Module):
        def forward(self,images):
            return images.square().flatten(1).sum(1)/2
    # Noise-free step must lower E: detects reversing the gradient sign.
    start=torch.full((2,3,32,32),0.02)
    moved=langevin(Quadratic(),start,steps=2,step_size=0.1,noise_std=0)
    torch.testing.assert_close(moved,start*0.9**2)
    energy=EnergyModel()
    assert energy(x).shape==(2,)
    snapshot={k:v.clone() for k,v in energy.state_dict().items()}
    assert all(p.grad is None for p in energy.parameters())
    generated=sample_energy(energy,2,steps=3,seed=7)
    assert torch.isfinite(generated).all() and generated.abs().max()<=1
    assert all(p.grad is None for p in energy.parameters())
    assert all(torch.equal(v,energy.state_dict()[k]) for k,v in snapshot.items())
    optimizer=torch.optim.Adam(energy.parameters(),lr=0.001)
    real_e,fake_e=energy(x),energy(generated)
    (real_e.mean()-fake_e.mean()+0.1*(real_e.square().mean()+fake_e.square().mean())).backward()
    optimizer.step()
    assert any(not torch.equal(v,energy.state_dict()[k]) for k,v in snapshot.items())

    app=FastAPI()
    @app.get('/old')
    def old(): return {'preserved':True}
    app.include_router(router)
    saved={kind:os.environ.get(kind.upper()+'_MODEL_PATH') for kind in ['diffusion','energy']}
    try:
        with tempfile.TemporaryDirectory() as directory, TestClient(app) as client:
            for kind,model in [('diffusion',diffusion),('energy',energy)]:
                path=Path(directory)/(kind+'.pt')
                os.environ[kind.upper()+'_MODEL_PATH']=str(path)
                load_model.cache_clear()
                assert client.get(f'/{kind}/generate').status_code==503
                torch.save({'model_type':kind,'image_shape':[3,32,32],'state_dict':model.state_dict(),
                            'diffusion_steps':5,'energy_step_size':10.0,'energy_noise_std':0.005},path)
                query=f'/{kind}/generate?num_samples=2&seed=7'+('&steps=3' if kind=='energy' else '')
                r=client.get(query)
                assert r.status_code==200,r.text
                with Image.open(BytesIO(r.content)) as img:
                    assert img.format=='PNG' and img.mode=='RGB' and img.size==(280,144)
                assert client.get(query).content==r.content
                assert client.get(f'/{kind}/generate?num_samples=17').status_code==422
                assert client.get(f'/{kind}/generate?seed=-1').status_code==422
                assert client.get(f'/{kind}/health').json()['checkpoint_exists']
            assert client.get('/energy/generate?steps=0').status_code==422
            assert client.get('/energy/generate?steps=501').status_code==422
            assert client.get('/old').json()=={'preserved':True}
    finally:
        load_model.cache_clear()
        for kind,value in saved.items():
            key=kind.upper()+'_MODEL_PATH'
            if value is None: os.environ.pop(key,None)
            else: os.environ[key]=value
    print('PASS: time embedding, diffusion schedule, both models/updates, Langevin sign and input gradients,')
    print('seeded RGB PNGs, missing weights, request bounds, and preservation of existing routes.')


if __name__=='__main__':
    main()
