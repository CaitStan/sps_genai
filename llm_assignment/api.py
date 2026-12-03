import logging
from functools import lru_cache
from threading import Lock
from typing import Literal
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from .common import MODEL_DIR, FORMAT, load, generate, format_ok

router=APIRouter(tags=['Module 9 and Assignment 5 - GPT-2'])
_lock=Lock()


class TextGenerationRequest(BaseModel):
    start_word: str = Field(min_length=1,max_length=1500,description='Question or prompt (class activity field name).')
    length: int = Field(default=32,ge=8,le=96,description='Maximum new tokens; output may stop earlier.')
    stage: Literal['sft','rl'] = 'rl'


@lru_cache(maxsize=2)
def cached_model(stage):
    return load(stage,'cpu')


@router.post('/generate_with_llm')
def generate_with_llm(request:TextGenerationRequest):
    if not request.start_word.strip():
        raise HTTPException(422,'Question must contain non-whitespace characters')
    try:
        with _lock:
            model,tok=cached_model(request.stage)
            text=generate(model,tok,request.start_word,request.length)
        return {'generated_text':text,'stage':request.stage,'target_format':FORMAT,'format_ok':format_ok(text)}
    except Exception as exc:
        logging.getLogger(__name__).exception('GPT-2 generation failed')
        raise HTTPException(503,'GPT-2 model unavailable; check the base model and trained adapter files') from exc


@router.get('/llm/health')
def llm_health():
    return {'sft_adapter_exists':(MODEL_DIR/'sft/adapter_model.safetensors').is_file(),
            'rl_adapter_exists':(MODEL_DIR/'rl/adapter_model.safetensors').is_file(),
            'target_format':FORMAT}
