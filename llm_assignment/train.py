"""Train SFT first, then genuine sampled policy-gradient RL. See README for commands."""
import argparse
import hashlib
import json
import random
import time
import torch
from torch.utils.data import Dataset, DataLoader
from peft import LoraConfig, PeftModel, get_peft_model
from .common import ROOT, MODEL_DIR, MODEL_ID, REVISION, base_model, tokenizer, prompt_text, generate, reward, format_ok


class QADataset(Dataset):
    def __init__(self, rows, tok): self.rows,self.tok=rows,tok
    def __len__(self): return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index]
        prompt=self.tok.encode(prompt_text(row['question']),add_special_tokens=False)[:96]
        answer=self.tok.encode(' '+row['answer'],add_special_tokens=False)[:127-len(prompt)]
        ids=prompt+answer+[self.tok.eos_token_id]
        labels=[-100]*len(prompt)+answer+[self.tok.eos_token_id]
        n=len(ids)
        return {'input_ids':torch.tensor(ids+[self.tok.pad_token_id]*(128-n)),
                'attention_mask':torch.tensor([1]*n+[0]*(128-n)),
                'labels':torch.tensor(labels+[-100]*(128-n))}


@torch.no_grad()
def validation_loss(model,loader,device):
    model.eval(); total=0; count=0
    for batch in loader:
        batch={k:v.to(device) for k,v in batch.items()}
        n=int((batch['labels'][:,1:]!=-100).sum())
        total+=float(model(**batch).loss)*n; count+=n
    return total/count


def evaluate(model,tok,rows,length=32):
    model.eval(); results=[]
    for row in rows:
        text=generate(model,tok,row['question'],length)
        results.append({'question':row['question'],'generated_text':text,'reward':reward(text),'format_ok':format_ok(text)})
    return {'count':len(results),'format_success_rate':sum(r['format_ok'] for r in results)/len(results),
            'mean_reward':sum(r['reward'] for r in results)/len(results),'examples':results}


def token_logprobs(model,ids,mask,prompt_length):
    logits=model(input_ids=ids,attention_mask=mask,use_cache=False).logits[:,:-1]
    return logits.log_softmax(-1).gather(-1,ids[:,1:,None]).squeeze(-1)[:,prompt_length-1:]


def rollout_mask(tokens,eos):
    # Include the first EOS action, exclude every subsequent pad/EOS token.
    hits=(tokens==eos).long()
    return (hits.cumsum(1)-hits==0).float()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['sft','rl'],required=True)
    p.add_argument('--data',type=str,default=str(ROOT/'training_data/nectar_subset.json'))
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--updates',type=int,default=400)
    p.add_argument('--device',default='auto')
    p.add_argument('--eval-count',type=int,default=32)
    p.add_argument('--length',type=int,default=32)
    p.add_argument('--learning-rate',type=float,default=0.0003)
    p.add_argument('--kl-weight',type=float,default=0.005)
    p.add_argument('--eval-offset',type=int,default=32)
    args=p.parse_args()
    if min(args.epochs,args.updates,args.eval_count,args.length) < 1 or args.eval_offset < 0 or args.learning_rate <= 0 or args.kl_weight < 0:
        p.error('Counts and learning rate must be positive; offset and KL weight must be nonnegative')
    torch.manual_seed(42); random.seed(42); torch.set_num_threads(4)
    if args.device=='auto': args.device='mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    device=args.device; tok=tokenizer(); data=json.load(open(args.data))
    if args.stage == 'rl' and args.eval_offset+args.eval_count > len(data['test']):
        p.error('Requested evaluation slice exceeds the held-out split')
    out=MODEL_DIR/args.stage; out.mkdir(parents=True,exist_ok=True)
    metadata={'stage':args.stage,'base_model':MODEL_ID,'revision':REVISION,'seed':42,'device':device,
              'train_count':len(data['train']),'test_count':len(data['test']),
              'data_sha256':hashlib.sha256(open(args.data,'rb').read()).hexdigest(),'history':[]}
    start=time.time()
    if args.stage=='sft':
        model=get_peft_model(base_model(),LoraConfig(r=8,lora_alpha=16,lora_dropout=0.0,
                  target_modules=['c_attn','c_proj'],fan_in_fan_out=True,task_type='CAUSAL_LM')).to(device)
        model.print_trainable_parameters()
        train=DataLoader(QADataset(data['train'],tok),batch_size=4,shuffle=True)
        test=DataLoader(QADataset(data['test'],tok),batch_size=4)
        optimizer=torch.optim.AdamW(model.parameters(),lr=0.0003)
        metadata['initial_validation_loss']=validation_loss(model,test,device)
        for epoch in range(args.epochs):
            model.train(); total=0
            for batch in train:
                optimizer.zero_grad(set_to_none=True)
                loss=model(**{k:v.to(device) for k,v in batch.items()}).loss
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1); optimizer.step(); total+=loss.item()
            val=validation_loss(model,test,device)
            row={'epoch':epoch+1,'train_loss':total/len(train),'validation_loss':val}
            metadata['history'].append(row); print(row,flush=True)
            model.save_pretrained(out)
        metadata['method']='Supervised next-token cross-entropy on answer tokens; question/padding labels masked; LoRA rank 8'
    else:
        model=PeftModel.from_pretrained(base_model(),MODEL_DIR/'sft',is_trainable=True).to(device)
        reference=PeftModel.from_pretrained(base_model(),MODEL_DIR/'sft').to(device).eval().requires_grad_(False)
        model.eval() # LoRA remains trainable; deterministic dropout-free rollout and likelihood.
        metadata['before']=evaluate(model,tok,data['test'][args.eval_offset:args.eval_offset+args.eval_count],args.length)
        print('Before RL:',{k:v for k,v in metadata['before'].items() if k!='examples'},flush=True)
        optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=args.learning_rate)
        group=4; kl_weight=args.kl_weight
        for step in range(args.updates):
            question=random.choice(data['train'])['question']
            inputs=tok(prompt_text(question),return_tensors='pt',truncation=True,max_length=128)
            inputs={k:v.to(device).repeat(group,1) for k,v in inputs.items()}
            n=inputs['input_ids'].shape[1]
            with torch.no_grad():
                ids=model.generate(**inputs,max_new_tokens=args.length,do_sample=True,temperature=1.0,top_k=0,top_p=1.0,
                                   pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
            continuation=ids[:,n:]; active=rollout_mask(continuation,tok.eos_token_id)
            mask=torch.cat([inputs['attention_mask'],active.long()],1)
            texts=tok.batch_decode(continuation,skip_special_tokens=True)
            rewards=torch.tensor([reward(t) for t in texts],device=device)
            advantages=(rewards-(rewards.sum()-rewards)/(group-1)).detach()
            optimizer.zero_grad(set_to_none=True)
            logp=token_logprobs(model,ids,mask,n)
            with torch.no_grad(): ref_logp=token_logprobs(reference,ids,mask,n)
            # On-policy REINFORCE with leave-one-out baseline. Sampled KL cost is
            # part of the detached return; gradient uses log pi, not a fake SFT target.
            kl_sequence=((logp.detach()-ref_logp)*active).sum(1)
            returns=advantages-kl_weight*kl_sequence
            loss=-(returns*(logp*active).sum(1)).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1); optimizer.step()
            row={'update':step+1,'mean_reward':float(rewards.mean()),'format_success_rate':sum(format_ok(t) for t in texts)/group,
                 'loss':loss.item(),'sampled_log_ratio':float(kl_sequence.mean())}
            metadata['history'].append(row)
            if step%10==0: print(row,flush=True)
        model.save_pretrained(out)
        metadata['after']=evaluate(model,tok,data['test'][args.eval_offset:args.eval_offset+args.eval_count],args.length)
        metadata.update(method='On-policy REINFORCE with leave-one-out baseline and sampled KL cost to frozen SFT reference',
                        group_size=group,learning_rate=args.learning_rate,kl_weight=kl_weight,max_new_tokens=args.length,eval_offset=args.eval_offset)
        print('After RL:',{k:v for k,v in metadata['after'].items() if k!='examples'},flush=True)
    metadata['arguments']=vars(args)
    for weights in out.glob('*.safetensors'): weights.chmod(0o644)
    metadata['elapsed_seconds']=time.time()-start
    (out/'training_metrics.json').write_text(json.dumps(metadata,indent=2))
    print('Saved',out,flush=True)

if __name__=='__main__': main()
