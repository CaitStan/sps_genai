"""Small offline tests for reward, EOS masking, answer masking and route validation."""
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from llm_assignment.common import reward,format_ok
from llm_assignment.train import rollout_mask, QADataset
from llm_assignment import api


def main():
    assert reward('')==0
    assert format_ok('This is an answer.') and reward('This is an answer.')==1
    assert not format_ok('This is an answer')
    assert not format_ok('This is\nan answer.')
    assert not format_ok('.')
    mask=rollout_mask(torch.tensor([[1,9,9,9],[1,2,3,4]]),9)
    assert torch.equal(mask,torch.tensor([[1.,1.,0.,0.],[1.,1.,1.,1.]]))
    class TinyTokenizer:
        eos_token_id=9; pad_token_id=9
        def encode(self,text,**kwargs): return [1,2,3]
    row=QADataset([{'question':'Question?','answer':'Answer.'}],TinyTokenizer())[0]
    assert row['labels'].tolist()[:7]==[-100,-100,-100,1,2,3,9]
    assert row['attention_mask'].sum()==7
    assert (row['labels'][7:]==-100).all()
    app=FastAPI();app.include_router(api.router);client=TestClient(app)
    for body in [{'start_word':''},{'start_word':'   '},{'start_word':'Hi','length':0},{'start_word':'Hi','stage':'bad'}]:
        assert client.post('/generate_with_llm',json=body).status_code==422
    original=api.cached_model
    def missing(stage): raise FileNotFoundError('test')
    api.cached_model=missing
    try: assert client.post('/generate_with_llm',json={'start_word':'Hi'}).status_code==503
    finally: api.cached_model=original
    # Reward-weighted policy gradient raises likelihood of a rewarded action.
    logits=torch.tensor([0.,0.],requires_grad=True)
    loss=-(torch.tensor([1.,-1.])*logits.log_softmax(0)).mean()
    loss.backward()
    assert logits.grad[0]<0 and logits.grad[1]>0
    print('PASS: reward, EOS action mask, supervised labels, API bounds, missing model, policy-gradient sign')

if __name__=='__main__': main()
