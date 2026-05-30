"""
5클래스 그룹핑(NEV/MEL/BCC/MISC/SK) 가설 검증.
GT개념 -> 5클래스, 예측개념 -> 5클래스 선형프로브로 상한이 오르는지 본다.
(derm7pt 표준 Kawahara grouping)
"""
import os, warnings
warnings.filterwarnings("ignore")
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader
from src.data.derm7pt import Derm7PtDataset
from src.models.cbm_factory import UniversalFlexibleCBM

CKPT="checkpoints/resnet50/derm7pt_baseline_full.pt"; LATENT=5
device="cuda" if torch.cuda.is_available() else "cpu"

# Kawahara 표준 5그룹
GROUP = {
 'clark nevus':'NEV','reed or spitz nevus':'NEV','dermal nevus':'NEV','blue nevus':'NEV',
 'congenital nevus':'NEV','combined nevus':'NEV','recurrent nevus':'NEV',
 'melanoma (less than 0.76 mm)':'MEL','melanoma (in situ)':'MEL','melanoma (0.76 to 1.5 mm)':'MEL',
 'melanoma (more than 1.5 mm)':'MEL','melanoma metastasis':'MEL','melanoma':'MEL',
 'basal cell carcinoma':'BCC','seborrheic keratosis':'SK',
 'vascular lesion':'MISC','lentigo':'MISC','dermatofibroma':'MISC','melanosis':'MISC','miscellaneous':'MISC',
}
GROUPS=['NEV','MEL','BCC','MISC','SK']; G2I={g:i for i,g in enumerate(GROUPS)}

def build(split):
    cfg=Derm7PtDataset.get_default_config(); cfg["concept_config_path"]="data/derm7pt/concept_config.json"
    return Derm7PtDataset(csv_path="data/derm7pt/meta/meta.csv",image_dir="data/derm7pt/images",split=split,config=cfg)

@torch.no_grad()
def collect(model, ds):
    loader=DataLoader(ds,batch_size=64,shuffle=False,num_workers=8)
    gt_c,pred_c,y5=[],[],[]
    # 원본 diagnosis 문자열로 5그룹 라벨 만들기
    idx2diag={v:k for k,v in ds.target_to_idx.items()}
    for img,concepts,target in loader:
        img=img.to(device); _,clog,_=model(img); probs=torch.sigmoid(clog)
        gt_c.append(concepts.numpy()); pred_c.append(probs.cpu().numpy())
        for t in target.view(-1).long().numpy():
            y5.append(G2I[GROUP[idx2diag[int(t)]]])
    return np.concatenate(gt_c),np.concatenate(pred_c),np.array(y5)

def probe(Xtr,ytr,Xte,yte,K,epochs=300,lr=0.05,wd=1e-4):
    Xtr=torch.tensor(Xtr,dtype=torch.float32,device=device); Xte=torch.tensor(Xte,dtype=torch.float32,device=device)
    yt=torch.tensor(ytr,dtype=torch.long,device=device)
    counts=np.bincount(ytr,minlength=K).astype(float); counts[counts==0]=1
    w=1.0/counts; w=w/w.sum()*K
    crit=nn.CrossEntropyLoss(weight=torch.tensor(w,dtype=torch.float32,device=device))
    clf=nn.Linear(Xtr.shape[1],K).to(device); opt=torch.optim.Adam(clf.parameters(),lr=lr,weight_decay=wd)
    for _ in range(epochs): opt.zero_grad(); l=crit(clf(Xtr),yt); l.backward(); opt.step()
    clf.eval()
    with torch.no_grad(): trp=clf(Xtr).argmax(1).cpu().numpy(); tep=clf(Xte).argmax(1).cpu().numpy()
    bal=np.mean([ (tep[yte==c]==c).mean() for c in range(K) if (yte==c).sum()>0])
    return (trp==ytr).mean(),(tep==yte).mean(),bal

def main():
    tr,te=build("train"),build("test"); num_sup=tr.config["num_concepts"]; K=5
    model=UniversalFlexibleCBM("timm","resnet50",num_concepts=num_sup+LATENT,num_classes=tr.config["num_classes"],pretrained=False)
    model.load_state_dict(torch.load(CKPT,map_location=device,weights_only=True)); model.to(device).eval()
    gtr,ptr,ytr=collect(model,tr); gte,pte,yte=collect(model,te)
    print("=== 5클래스 그룹핑 (NEV/MEL/BCC/MISC/SK) ===")
    print("train 분포:",dict(zip(GROUPS,np.bincount(ytr,minlength=K))))
    print("test  분포:",dict(zip(GROUPS,np.bincount(yte,minlength=K))))
    print(f"다수클래스 baseline(test): {np.bincount(yte).max()/len(yte)*100:.1f}% | 랜덤 {100/K:.1f}%")
    a,b,c=probe(gtr,ytr,gte,yte,K); print(f"\nGT개념(28d)  -> 5클래스: train {a*100:.1f}% | test {b*100:.1f}% | balanced {c*100:.1f}%  (상한)")
    a,b,c=probe(ptr,ytr,pte,yte,K); print(f"예측개념(33d)-> 5클래스: train {a*100:.1f}% | test {b*100:.1f}% | balanced {c*100:.1f}%")

if __name__=="__main__": main()
