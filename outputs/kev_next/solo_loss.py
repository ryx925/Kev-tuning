import torch
from torch.nn import functional as F
def objectives(z,targets,mode):
 # The negative is followed by the rewrite of exactly the same source activity.
 assert z.shape==(targets.shape[0],2)
 raw=z[:,1]-z[:,0]
 neg,pos=raw[::2],raw[1::2]
 ce=F.cross_entropy(z,targets,label_smoothing=.08)
 rank=F.softplus(1+neg-pos).mean()
 if mode=='base':return ce+.15*rank,ce
 # Increase separation from errors in other examples and put extra pressure on the top quartile of negatives.
 hard=neg.topk(max(1,(len(neg)+3)//4)).values
 tail=F.softplus(1.75+hard[:,None]-pos[None,:]).mean()
 cost=F.softplus(neg+.5).mean()
 return ce+.20*rank+.25*tail+.30*cost,ce

