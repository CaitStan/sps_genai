"""Train on CIFAR-10: python -m generative_assignment.train --model diffusion|energy"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
from torchvision import transforms

from .models import DiffusionUNet, EnergyModel
from .sampling import cosine_schedule, langevin, sample_diffusion, sample_energy, image_grid_png

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=["diffusion","energy"],required=True)
    parser.add_argument("--epochs",type=int,default=12)
    parser.add_argument("--batch-size",type=int,default=128)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--device",choices=["auto","cpu","cuda","mps"],default="auto")
    parser.add_argument("--data-dir",type=Path,default=ROOT/"data")
    parser.add_argument("--output-dir",type=Path,default=None)
    parser.add_argument("--langevin-steps",type=int,default=20)
    args = parser.parse_args()
    if min(args.epochs,args.batch_size,args.langevin_steps) < 1:
        parser.error("epochs, batch-size and langevin-steps must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(args.device)
    transform = transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.5,)*3,(0.5,)*3)])
    print(f"Preparing CIFAR-10; {args.model} on {device}",flush=True)
    dataset = CIFAR10(args.data_dir,train=True,download=True,transform=transform)
    loader = DataLoader(dataset,batch_size=args.batch_size,shuffle=True,num_workers=0,
                        generator=torch.Generator().manual_seed(args.seed))
    model = (DiffusionUNet() if args.model == "diffusion" else EnergyModel()).to(device)
    learning_rate = 0.0002 if args.model == "diffusion" else 0.0001
    optimizer = torch.optim.Adam(model.parameters(),lr=learning_rate,betas=(0.9,0.999))
    ema = copy.deepcopy(model).eval().requires_grad_(False) if args.model == "diffusion" else None
    abar = cosine_schedule(100)[2].to(device)
    replay = torch.rand(2048,3,32,32,device=device)*2-1 if args.model == "energy" else None
    output = args.output_dir or ROOT/"models"/args.model
    output.mkdir(parents=True,exist_ok=True)
    history=[]
    start=time.perf_counter()
    for epoch in range(1,args.epochs+1):
        model.train()
        total,seen=0.0,0
        positive_total,negative_total=0.0,0.0
        for images,_ in loader:
            images=images.to(device)
            count=len(images)
            optimizer.zero_grad(set_to_none=True)
            if args.model == "diffusion":
                t=torch.randint(0,100,(count,),device=device)
                noise=torch.randn_like(images)
                a=abar[t,None,None,None]
                noisy=a.sqrt()*images+(1-a).sqrt()*noise
                loss=F.mse_loss(model(noisy,t),noise)
            else:
                # Persistent contrastive divergence: 95% replay, 5% fresh noise.
                indexes=torch.randint(0,len(replay),(count,),device=device)
                initial=replay[indexes].clone()
                fresh=torch.rand(count,1,1,1,device=device)<0.05
                initial=torch.where(fresh,torch.rand_like(initial)*2-1,initial)
                fake=langevin(model,initial,steps=args.langevin_steps)
                replay[indexes]=fake
                positive=model((images+0.005*torch.randn_like(images)).clamp(-1,1))
                negative=model(fake.detach())
                # Lower real energy, raise sampled energy; penalize large energies.
                loss=positive.mean()-negative.mean()+0.1*(positive.square().mean()+negative.square().mean())
                positive_total+=positive.detach().mean().item()*count
                negative_total+=negative.detach().mean().item()*count
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step()
            if ema is not None:
                with torch.no_grad():
                    for average,current in zip(ema.parameters(),model.parameters()):
                        average.lerp_(current,0.005)
            value=loss.item()
            if not math.isfinite(value):
                raise RuntimeError("Non-finite training loss")
            total+=value*count
            seen+=count
        row={"epoch":epoch,"examples":seen,"loss":total/seen}
        if replay is not None:
            row.update(real_energy=positive_total/seen,sampled_energy=negative_total/seen)
        history.append(row)
        inference_model=ema if ema is not None else model
        checkpoint={"model_type":args.model,"image_shape":[3,32,32],"dataset":"CIFAR-10",
                    "epoch":epoch,"seed":args.seed,"diffusion_steps":100,
                    "energy_step_size":10.0,"energy_noise_std":0.005,
                    "state_dict":{k:v.detach().cpu().clone() for k,v in inference_model.state_dict().items()}}
        tmp=output/"checkpoint.tmp"
        torch.save(checkpoint,tmp)
        tmp.replace(output/"cifar10.pt")
        metrics={"model":args.model,"training_examples":len(dataset),"seed":args.seed,
                 "epochs_completed":epoch,"batch_size":args.batch_size,"device":str(device),
                 "learning_rate":learning_rate,"diffusion_steps":100,"ema_decay":0.995 if ema is not None else None,
                 "langevin_training_steps":args.langevin_steps if replay is not None else None,
                 "elapsed_seconds":time.perf_counter()-start,"history":history,
                 "note":"Final epoch checkpoint; diffusion weights use EMA. Loss is not image-quality accuracy."}
        (output/"training_metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
        if epoch == 1 or epoch % 4 == 0 or epoch == args.epochs:
            samples=(sample_diffusion(inference_model,16,seed=123) if ema is not None
                     else sample_energy(model,16,steps=200,seed=123))
            png=image_grid_png(samples)
            (output/f"samples_epoch_{epoch:03d}.png").write_bytes(png)
            (output/"samples.png").write_bytes(png)
        print(f"{args.model} epoch {epoch}/{args.epochs}: loss={row['loss']:.6f}; elapsed={time.perf_counter()-start:.0f}s",flush=True)
    print(f"Saved {output}",flush=True)


if __name__ == "__main__":
    main()
