import torch
def optimizer(m,params,cfg):
 if cfg['schedule']=='flat':return torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=.01)
 from layerwise import groups
 return torch.optim.AdamW(groups(m,cfg),lr=cfg['lr'],weight_decay=.01)
