from pathlib import Path
import hashlib
import numpy as np
import torch
from torchvision import models,transforms
from PIL import Image

root=Path(__file__).resolve().parent.parent  # project root
data=Path(__file__).resolve().parent/"raw"
weight=data/'resnet18-f37072fd.pth'
if hashlib.sha256(weight.read_bytes()).hexdigest()!="f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec":
    raise ValueError("Unexpected ResNet-18 weights.")
torch.set_num_threads(6)
torch.use_deterministic_algorithms(True)
net=models.resnet18(weights=None)
net.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True)
net.fc=torch.nn.Identity()
net.eval()
preprocess=transforms.Compose([transforms.ToTensor(),transforms.Resize((224,224),antialias=True),
    transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
with np.load(data/"images500.npz",allow_pickle=False) as batch, torch.inference_mode():
    x,c,idx,lbl=[batch[k] for k in ('images','counts','ids','labels')]
    outputs=[]
    for j in range(0,len(x),32):
        imgs=torch.stack([preprocess(Image.fromarray(img)) for img in x[j:j+32]])
        outputs.append(net(imgs).numpy())
        print(f"ResNet-18 features: {min(j+32,len(x))}/{len(x)}",flush=True)
    features=np.concatenate(outputs,axis=0)
    assert features.shape==(500,512) and np.isfinite(features).all()
    assert np.unique(features,axis=0).shape[0]==500
    out=root/'sgd_experiments'/'cifar10h_real500.npz'
    np.savez_compressed(out,features=features,labels=lbl,counts=c,ids=idx)
    print(out,hashlib.sha256(out.read_bytes()).hexdigest())
