import io
from pathlib import Path
import hashlib
import urllib.request
import shutil
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import sys

root=Path(__file__).resolve().parent.parent  # project root
sys.path.insert(0,str(root))
from sgd_experiments.D2 import choose

cache=Path(__file__).resolve().parent/"raw"
cache.mkdir(exist_ok=True)
sources=[
 ("cifar10h-counts.npy","https://raw.githubusercontent.com/jcpeterson/cifar-10h/master/data/cifar10h-counts.npy",
  "9b36b4550349af56c79083356312eb4af856cc5fd3caf1f669d40b9d0bbb69ff"),
 ("test.parquet","https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/test-00000-of-00001.parquet",
  "841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de"),
 ("resnet18-f37072fd.pth","https://download.pytorch.org/models/resnet18-f37072fd.pth",
  "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec")]
for name,url,digest in sources:
    path=cache/name
    if not path.is_file():
        temp=cache/(name+'.part')
        with urllib.request.urlopen(url,timeout=120) as response, temp.open('wb') as out:
            shutil.copyfileobj(response,out)
        if hashlib.sha256(temp.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source changed. Check SHA-256 for {name}.")
        temp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError(f"Check SHA-256 for {name}.")

c=np.load(cache/'cifar10h-counts.npy',allow_pickle=False)
test=pq.read_table(cache/'test.parquet')
labels=test['label'].to_numpy()
assert c.shape==(10000,10) and len(test)==10000 and c.sum()==511000
assert np.sum(c.argmax(1)==labels)==9921
ids=choose(c,500,0)
assert len(np.unique(ids))==500 and c[ids].sum()==25622
samples=test.take(ids)
images=np.stack([np.asarray(Image.open(io.BytesIO(v.as_py()['bytes'])).convert('RGB'))
                 for v in samples['img']])
assert images.shape==(500,32,32,3) and images.dtype==np.uint8
np.savez(cache/'images500.npz',images=images,labels=labels[ids],counts=c[ids],ids=ids)
print(len(images),"ordered CIFAR-10 test images.",int(c[ids].sum()),"votes.")
