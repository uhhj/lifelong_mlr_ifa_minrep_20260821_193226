from inputs import *
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from tokenizers import Tokenizer
from transformers import CLIPVisionModel,CLIPVisionConfig,CLIPTextModel,CLIPTextConfig,GPT2Config,GPT2Model
import torch.distributions as D
import random,yaml,math
from collections import OrderedDict
class EasyDict(dict):pass

def original_clip():
    pin=read(ROOT/'inputs.json')
    path=REF/'goal_multitask_model_ep96.pth'
    assert pin['goal']=='241d3370acfc04d694df04256956a97aa13cfdc2e651cf258d338f8e72988be7'
    assert sha(REF/'clip_tokenizer_goal.json')==pin['tokenizer']
    with torch.serialization.safe_globals([(EasyDict,"easydict.EasyDict")]):
        src=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    out={}
    for k,v in src['state_dict'].items():
        for pref in ['module.image_encoders.base_model.model.clip.','module.language_encoder.base_model.model.clip.']:
            if k.startswith(pref) and '.lora_' not in k:
                name=k[len(pref):].replace('.base_layer.','.')
                assert name.startswith(('vision_model.','text_model.')) and name not in out
                out[name]=v
    return out

def digest_tensors(state):
    return {k:hashlib.sha256(v.float().contiguous().numpy().tobytes()).hexdigest() for k,v in state.items()}
