import os
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = 'openai-community/gpt2'
REVISION = '607a30d783dfa663caf39e06633721c8d4cfcd7e'
MODEL_DIR = Path(os.environ.get('LLM_MODEL_DIR', str(ROOT / 'models/llm')))
FORMAT = 'A single-line answer of at least four words ending with a period.'


def base_source():
    return os.environ.get('LLM_BASE_MODEL', MODEL_ID)


def tokenizer():
    tok = AutoTokenizer.from_pretrained(base_source(), revision=REVISION)
    tok.pad_token = tok.eos_token
    return tok


def base_model():
    return AutoModelForCausalLM.from_pretrained(base_source(), revision=REVISION,
                                               attn_implementation='eager')


def prompt_text(question):
    return 'Question: ' + question.strip() + '\nAnswer:'


def format_ok(text):
    stripped = text.strip()
    return bool(len(stripped.split()) >= 4 and stripped.endswith('.') and '\n' not in stripped and '\r' not in stripped)


def reward(text):
    # Dense components ease exploration; exact success is reported separately.
    text = text.strip()
    if not text:
        return 0.0
    return float(0.5 * text.endswith('.') + 0.25 * ('\n' not in text and '\r' not in text)
                 + 0.25 * (len(text.split()) >= 4))


def load(stage='rl', device='cpu'):
    if stage not in ('sft','rl'):
        raise ValueError('stage must be sft or rl')
    model = PeftModel.from_pretrained(base_model(), MODEL_DIR / stage)
    return model.to(device).eval(), tokenizer()


@torch.no_grad()
def generate(model, tok, question, length=48, sample=False):
    inputs = tok(prompt_text(question), return_tensors='pt', truncation=True, max_length=128)
    inputs = {key:value.to(next(model.parameters()).device) for key,value in inputs.items()}
    kwargs = {'do_sample': sample, 'max_new_tokens': length, 'pad_token_id': tok.pad_token_id,
              'eos_token_id': tok.eos_token_id}
    if sample:
        kwargs.update(temperature=1.0, top_k=0, top_p=1.0)
    ids = model.generate(**inputs, **kwargs)
    # Decode only the continuation. No suffix/prefix insertion or format repair.
    return tok.decode(ids[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True).strip()
