"""Local2 evaluation utilities. Inference only: no training or threshold fitting on test."""
from pathlib import Path
import hashlib, json, random, re, platform, statistics
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms
from torchvision.datasets.folder import IMG_EXTENSIONS
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
SCHEMA = 'iris-local2-evaluation-v1'

class convMixerLayer(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels=in_channel, 
            out_channels=out_channel, 
            groups=in_channel, 
            kernel_size=kernel_size,
            stride=1,
            padding="same"
        )
        self.pointwise = nn.Conv2d(in_channel, out_channel, 1, 1)
        self.activation = nn.GELU()
        self.batchnorm1 = nn.BatchNorm2d(out_channel)
        self.batchnorm2 = nn.BatchNorm2d(out_channel)
        #self.trans = MHSA(n_dims = out_channel, width=64, height=64, heads=4)
    
    def forward(self, x):
        ori = x
        #x = self.trans(x)
        x = self.depthwise(x)
        x = self.activation(x)
        x = self.batchnorm1(x) + ori
        x = self.pointwise(x)
        x = self.activation(x)
        x = self.batchnorm2(x)
        return x

class SiameseNetwork(nn.Module):
    def __init__(
        self,
        patch_size=3,
        kernel_size=3,
        h=64,
        depth=10,
        embedding_dim=64,
    ) -> None:
        super().__init__()
        self.depth = depth
        self.patch_embed = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=h, kernel_size=patch_size, stride=patch_size),  # One-channel grayscale iris input
            nn.GELU(),
            nn.BatchNorm2d(h)
        )
        convmix = [convMixerLayer(h, h, kernel_size) for i in range(depth)]
        self.convmix = nn.Sequential(*convmix)
        self.gbpool = nn.AdaptiveAvgPool2d((1, 1))
        # The output is a metric-learning embedding, not class logits.
        self.linear = nn.Linear(h, embedding_dim)
        #self.trans = MHSA(n_dims = h, width=21, height=21, heads=4)
    
    def forward(self, x):
        x = self.patch_embed(x)
        x = self.convmix(x)
        #---Transformer---#
        #x = self.trans(x)
        #-----------------#
        x = self.gbpool(x)
        x = x.view(x.shape[0], -1)
        x = self.linear(x)
        return x

def ComputeBiometricRocInterpolated(labels, distances):
    """ROC and linearly interpolated EER for distance <= threshold = genuine."""
    labels = np.asarray(labels)
    distances = np.asarray(distances, dtype=np.float64)
    if labels.ndim != 1 or labels.shape != distances.shape or not np.isin(labels, [0,1]).all():
        raise ValueError('Invalid labels/scores')
    if not np.isfinite(distances).all():
        raise ValueError('Non-finite distances')
    genuine = np.sort(distances[labels == 0])
    impostor = np.sort(distances[labels == 1])
    if genuine.size == 0 or impostor.size == 0:
        raise RuntimeError("Both genuine and impostor scores are required")

    thresholds = np.concatenate(([np.nextafter(np.min(distances), -np.inf)], np.unique(distances)))
    far = np.searchsorted(impostor, thresholds, side="right") / impostor.size
    tar = np.searchsorted(genuine, thresholds, side="right") / genuine.size
    frr = 1.0 - tar

    if hasattr(np, "trapezoid"):
        roc_auc = np.trapezoid(tar, far)
    else:
        roc_auc = np.trapz(tar, far)

    difference = far - frr
    upper_index = int(np.flatnonzero(difference >= 0)[0])
    lower_index = max(upper_index - 1, 0)

    if difference[upper_index] == 0:
        eer = float(far[upper_index])
        threshold = float(thresholds[upper_index])
    else:
        interpolation_weight = (
            -difference[lower_index]
            / (difference[upper_index] - difference[lower_index])
        )
        eer = far[lower_index] + interpolation_weight * (
            far[upper_index] - far[lower_index]
        )
        lower_threshold = thresholds[lower_index]
        upper_threshold = thresholds[upper_index]
        if np.isfinite(lower_threshold) and np.isfinite(upper_threshold):
            threshold = lower_threshold + interpolation_weight * (
                upper_threshold - lower_threshold
            )
        else:
            threshold = upper_threshold if np.isfinite(upper_threshold) else lower_threshold

    # Observed operating point: nearest empirical FAR/FRR, then lower FAR.
    index = min(range(len(thresholds)), key=lambda i: (abs(far[i]-frr[i]), far[i], thresholds[i]))
    return {
        "operating_threshold": float(thresholds[index]),
        "thresholds": thresholds,
        "far": far,
        "tar": tar,
        "frr": frr,
        "roc_auc": float(roc_auc),
        "eer": float(eer),
        "eer_threshold": float(threshold),
    }


def hash_file(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): digest.update(chunk)
    return digest.hexdigest()

def write_json(path,value):
    with Path(path).open('w',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)

def subject(iris):
    m=re.fullmatch(r'(S\d+)[LR]',iris,re.I)
    if not m: raise ValueError(f'Unexpected iris class: {iris}')
    return m.group(1).upper()

def manifest(root,split):
    rows=[]
    for p in sorted((root/split).rglob('*')):
        if p.suffix.lower() in IMG_EXTENSIONS and p.is_file():
            rows.append({'path':p.relative_to(root).as_posix(),
                         'iris_class':p.parent.name,'sha256':hash_file(p)})
    rows.sort(key=lambda r:r['path'])
    if not rows: raise ValueError(f'No images in {split}')
    for r in rows: subject(r['iris_class'])
    digest=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    return {'split':split,'image_count':len(rows),'sha256':digest,'images':rows}

class Images(Dataset):
    def __init__(self,root,rows,size):
        self.root,self.rows=root,rows
        self.transform=transforms.Compose([transforms.Resize(tuple(size)),transforms.ToTensor()])
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        with Image.open(self.root/self.rows[i]['path']) as image:
            return self.transform(image.convert('L'))

def embeddings(model,root,man,normalization,device,batch_size):
    dataset=Images(root,man['images'],normalization['image_size'])
    loader=DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0)
    mean=torch.tensor(normalization['mean'],device=device).view(1,-1,1,1)
    std=torch.tensor(normalization['std'],device=device).view(1,-1,1,1)
    if not torch.isfinite(std).all() or (std<=0).any() or not torch.isfinite(mean).all():
        raise ValueError('Invalid normalization')
    chunks=[]
    model.eval()
    with torch.inference_mode():
        for x in tqdm(loader,desc=f"{man['split']} embeddings"):
            chunks.append(model((x.to(device)-mean)/std).cpu().numpy())
    result=np.concatenate(chunks).astype(np.float64)
    if result.ndim!=2 or not np.isfinite(result).all(): raise ValueError('Invalid embeddings')
    return result

def pair_scores(emb,man):
    rows=man['images']
    i,j=np.triu_indices(len(rows),1)
    classes=np.asarray([r['iris_class'] for r in rows])
    people=np.asarray([subject(c) for c in classes])
    paths=np.asarray([r['path'] for r in rows])
    labels=(classes[i]!=classes[j]).astype(np.int64)
    distances=np.linalg.norm(emb[i]-emb[j],axis=1)
    frame=pd.DataFrame({'image1':paths[i],'image2':paths[j],
        'subject1':people[i],'subject2':people[j],
        'label':labels,'pair_type':np.where(labels==0,'genuine','impostor'),
        'subtype':np.where(labels==0,'same_iris',np.where(people[i]==people[j],
                    'same_subject_opposite_eye','cross_subject_impostor')),
        'distance':distances})
    validate_scores(frame)
    return frame

def validate_scores(frame):
    required={'image1','image2','label','distance','subject1','subject2','subtype'}
    if not required.issubset(frame) or frame.empty: raise ValueError('Invalid/empty score table')
    if not frame.label.isin([0,1]).all(): raise ValueError('Invalid labels')
    if not np.isfinite(frame.distance.to_numpy()).all() or (frame.distance<0).any():
        raise ValueError('Invalid distances')
    if frame.image1.eq(frame.image2).any(): raise ValueError('Self pair')
    keys=[tuple(sorted((a,b))) for a,b in zip(frame.image1,frame.image2)]
    if len(set(keys))!=len(keys): raise ValueError('Duplicate/reverse pair')
    expected=np.array([int(Path(a).parent.name!=Path(b).parent.name)
                       for a,b in zip(frame.image1,frame.image2)])
    if not np.array_equal(expected,frame.label.to_numpy()): raise ValueError('Label/path mismatch')

def rates(labels,distances,threshold):
    y=np.asarray(labels); d=np.asarray(distances,dtype=float)
    if y.shape!=d.shape or not np.isin(y,[0,1]).all() or not np.isfinite(d).all():
        raise ValueError('Invalid metric inputs')
    if not np.isfinite(threshold): raise ValueError('Nonfinite operating threshold')
    genuine=y==0; impostor=y==1; accepted=d<=threshold
    ta=int(np.sum(genuine&accepted)); fr=int(np.sum(genuine&~accepted))
    fa=int(np.sum(impostor&accepted)); tr=int(np.sum(impostor&~accepted))
    fmr=fa/int(impostor.sum()) if impostor.any() else None
    fnmr=fr/int(genuine.sum()) if genuine.any() else None
    return {'threshold':float(threshold),'genuine_count':int(genuine.sum()),
            'impostor_count':int(impostor.sum()),'true_accept_count':ta,
            'false_reject_count':fr,'false_accept_count':fa,'true_reject_count':tr,
            'fmr':fmr,'fnmr':fnmr,'tar':1-fnmr if fnmr is not None else None,
            'balanced_accuracy':1-(fmr+fnmr)/2 if fmr is not None and fnmr is not None else None}

def classification(frame,threshold,equal_prior=False):
    y=frame.label.to_numpy(); pred=(frame.distance.to_numpy()>threshold).astype(int)
    if not np.any(y==0) or not np.any(y==1): raise ValueError('Both classes required')
    weights=np.ones(len(y),dtype=float)/len(y)
    if equal_prior:
        weights=np.where(y==0,0.5/np.sum(y==0),0.5/np.sum(y==1))
    cm=np.zeros((2,2),dtype=float)
    np.add.at(cm,(y,pred),weights)
    per={}
    for k,name in ((0,'genuine'),(1,'impostor')):
        tp=cm[k,k]; fp=cm[:,k].sum()-tp; fn=cm[k,:].sum()-tp
        precision=tp/(tp+fp) if tp+fp else 0.0
        recall=tp/(tp+fn) if tp+fn else 0.0
        per[name]={'precision':float(precision),'recall':float(recall),
                   'f1':float(2*precision*recall/(precision+recall)) if precision+recall else 0.0}
    return {'prior':'equal_50_50' if equal_prior else 'observed_pairs',
            'threshold':float(threshold),'accuracy':float(np.trace(cm)),
            'balanced_accuracy':float(np.mean([x['recall'] for x in per.values()])),
            'macro_precision':float(np.mean([x['precision'] for x in per.values()])),
            'macro_recall':float(np.mean([x['recall'] for x in per.values()])),
            'macro_f1':float(np.mean([x['f1'] for x in per.values()])),
            'per_class':per,'confusion_mass_rows_actual_columns_predicted':cm.tolist(),
            'class_order':['genuine','impostor'],'zero_division':0}

def evaluate_all_pairs(data_root,checkpoint_path,result_dir,seed=2026):
    root=Path(data_root); cp=Path(checkpoint_path); out=Path(result_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Results already exist; choose a new RESULT_NAME, preserving old scores')
    if not cp.is_file(): raise FileNotFoundError(cp)
    cp_hash=hash_file(cp)
    # Trusted local checkpoint includes Python/NumPy RNG state; not weights-only.
    ck=torch.load(cp,map_location='cpu',weights_only=False)
    if ck.get('checkpoint_version')!=7: raise ValueError('Expected Local2 checkpoint version 7')
    if ck['reproducibility']['global_seed']!=seed: raise ValueError('Seed mismatch')
    if ck['model_config']['architecture']!='SiameseNetwork': raise ValueError('Wrong architecture')
    if ck['distance_metric']!='L2 (Euclidean)': raise ValueError('Wrong distance')
    if ck['normalization']['color_mode']!='L': raise ValueError('Expected grayscale')
    if ck['normalization']['image_size']!=ck['model_config']['input_size']:
        raise ValueError('Input size mismatch')
    if not ck['threshold_source'].startswith('validation empirical'):
        raise ValueError('Expected validation empirical threshold')
    device=torch.device(ck['environment']['device'])
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('GPU-calibrated checkpoint: use CUDA as during training; do not silently recalibrate on CPU')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    model=SiameseNetwork(**ck['model_config']['constructor_kwargs']).to(device)
    model.load_state_dict(ck['model_state_dict']); model.eval()
    manifests={s:manifest(root,s) for s in ('train','validation','test')}
    for s in ('train','validation'):
        if manifests[s]!=ck['data_manifest'][s]: raise ValueError(f'{s} data changed since training')
    subjects={s:{subject(r['iris_class']) for r in m['images']} for s,m in manifests.items()}
    for a,b in (('train','validation'),('train','test'),('validation','test')):
        if subjects[a]&subjects[b]: raise ValueError(f'Subject leakage: {a}/{b}')
        if {r['sha256'] for r in manifests[a]['images']}&{r['sha256'] for r in manifests[b]['images']}:
            raise ValueError(f'Identical image content in {a}/{b}')
    batch=int(ck['run_config']['batch_size'])
    validation_emb=embeddings(model,root,manifests['validation'],ck['normalization'],device,batch)
    val=pair_scores(validation_emb,manifests['validation'])
    val_roc=ComputeBiometricRocInterpolated(val.label.to_numpy(),val.distance.to_numpy())
    if not np.isclose(val_roc['eer'],ck['validation_metrics']['eer'],atol=1e-6,rtol=0):
        raise RuntimeError('Validation EER mismatch; investigate before opening test scores')
    if not np.isclose(val_roc['roc_auc'],ck['validation_metrics']['roc_auc'],atol=1e-6,rtol=0):
        raise RuntimeError('Validation AUC mismatch; investigate before opening test scores')
    if abs(val_roc['operating_threshold']-ck['threshold'])>1e-5:
        raise RuntimeError('Validation empirical threshold mismatch')
    threshold=float(ck['threshold'])
    val_rates=rates(val.label.to_numpy(),val.distance.to_numpy(),threshold)
    # No threshold changes after this point. Test ROC/EER are descriptive only.
    test_emb=embeddings(model,root,manifests['test'],ck['normalization'],device,batch)
    test=pair_scores(test_emb,manifests['test'])
    y=test.label.to_numpy(); d=test.distance.to_numpy()
    roc=ComputeBiometricRocInterpolated(y,d)
    test['prediction_label']=(d>threshold).astype(int)
    test['prediction']=np.where(d<=threshold,'genuine','impostor')
    points=[]
    for p in ck['target_far_points']:
        points.append({'target_validation_fmr':p['target_far'],
                       'validation_fmr_saved':p['validation_far'],
                       'validation_tar_saved':p['validation_tar'],
                       'test_at_frozen_validation_threshold':rates(y,d,p['threshold'])})
    metrics={'schema':SCHEMA,'selected_epoch':int(ck['epoch']),'seed':seed,
             'threshold_source':ck['threshold_source'],
             'decision_rule':'distance <= threshold means genuine (label 0)',
             'test_roc_auc':roc['roc_auc'],'test_eer_interpolated_diagnostic':roc['eer'],
             'test_eer_threshold_diagnostic_only':roc['eer_threshold'],
             'test_at_frozen_validation_threshold':rates(y,d,threshold),
             'validation_recomputed_at_frozen_threshold':val_rates,
             'target_validation_fmr_operating_points':points,
             'image_count':len(test_emb),'iris_count':len({r['iris_class'] for r in manifests['test']['images']}),
             'subject_count':len(subjects['test']),'pair_count':len(test),
             'fmr_numeric_step_not_confidence':1/int((y==1).sum()),
             'subgroups':{s:rates(g.label.to_numpy(),g.distance.to_numpy(),threshold)
                          for s,g in test.groupby('subtype')},
             'confidence_intervals':'not estimated; pairs share images and subjects',
             'scope':'ROI-based offline single-iris verification; excludes upstream ROI failures'}
    out.mkdir(parents=True,exist_ok=True)
    test.to_csv(out/'test_scores_all_pairs.csv',index=False,float_format='%.17g')
    val.to_csv(out/'validation_scores_all_pairs.csv',index=False,float_format='%.17g')
    np.savez_compressed(out/'embeddings.npz',validation=validation_emb,test=test_emb)
    pd.DataFrame({k:roc[k] for k in ('thresholds','far','tar','frr')}).rename(
        columns={'far':'fmr','frr':'fnmr'}).to_csv(out/'test_roc_det.csv',index=False,float_format='%.17g')
    write_json(out/'metrics_biometric.json',metrics)
    write_json(out/'data_manifest.json',manifests)
    environment={'python':platform.python_version(),'torch':str(torch.__version__),
                 'torchvision':str(torchvision.__version__),'numpy':np.__version__,
                 'device':str(device),'batch_size':batch,'cuda':torch.version.cuda,
                 'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None}
    provenance={'schema':SCHEMA,'seed':seed,'checkpoint_path':str(cp),
                'checkpoint_sha256':cp_hash,'selected_epoch':int(ck['epoch']),
                'threshold':threshold,'threshold_source':ck['threshold_source'],
                'test_pair_seed':int(ck['reproducibility']['test_pair_seed']),
                'normalization':ck['normalization'],'model_config':ck['model_config'],
                'test_manifest_sha256':manifests['test']['sha256'],'environment':environment,
                'training_environment':ck['environment'],
                'artifacts':{f:hash_file(out/f) for f in ('test_scores_all_pairs.csv',
                    'validation_scores_all_pairs.csv','embeddings.npz','metrics_biometric.json',
                    'test_roc_det.csv','data_manifest.json')}}
    write_json(out/'provenance.json',provenance)
    fig,axes=plt.subplots(1,3,figsize=(17,4.5))
    axes[0].plot(roc['far'],roc['tar'],label=f"AUC={roc['roc_auc']:.6f}")
    axes[0].scatter([metrics['test_at_frozen_validation_threshold']['fmr']],
                    [metrics['test_at_frozen_validation_threshold']['tar']],label='Frozen validation threshold')
    axes[0].set(xlabel='FMR',ylabel='TAR',title='Test ROC',xlim=(0,1),ylim=(0,1)); axes[0].legend()
    normal=statistics.NormalDist()
    # Probit display clips endpoints for plotting only; numerical rates are unchanged.
    probit=lambda a:np.array([normal.inv_cdf(float(x)) for x in np.clip(a,1e-6,1-1e-6)])
    axes[1].plot(probit(roc['far']),probit(roc['frr']))
    ticks=np.array([.0001,.001,.01,.1,.5,.9])
    axes[1].set_xticks(probit(ticks),['0.01%','0.1%','1%','10%','50%','90%'])
    axes[1].set_yticks(probit(ticks),['0.01%','0.1%','1%','10%','50%','90%'])
    axes[1].set(xlabel='FMR (probit)',ylabel='FNMR (probit)',title='Test DET')
    bins=np.histogram_bin_edges(d,bins=40)
    for label,name in ((0,'Genuine'),(1,'Impostor')):
        axes[2].hist(d[y==label],bins=bins,density=True,alpha=.6,label=name)
    axes[2].axvline(threshold,color='black',linestyle='--',label='Frozen threshold')
    axes[2].set(xlabel='Exact L2 distance',ylabel='Density',title='Score distributions'); axes[2].legend()
    for ax in axes: ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(out/'biometric_curves.png',dpi=200); plt.show()
    print(json.dumps(metrics,indent=2,ensure_ascii=False)); print('Saved:',out)
    return metrics

def evaluate_classification(result_dir,include_legacy_subset=False):
    out=Path(result_dir)
    provenance=json.loads((out/'provenance.json').read_text(encoding='utf-8'))
    if provenance['schema']!=SCHEMA: raise ValueError('Artifact schema mismatch')
    for f,digest in provenance['artifacts'].items():
        if hash_file(out/f)!=digest: raise ValueError(f'Artifact changed: {f}')
    cp=Path(provenance['checkpoint_path'])
    if hash_file(cp)!=provenance['checkpoint_sha256']: raise ValueError('Checkpoint changed')
    frame=pd.read_csv(out/'test_scores_all_pairs.csv',float_precision='round_trip')
    validate_scores(frame)
    threshold=provenance['threshold']
    if not np.array_equal(frame.prediction_label.to_numpy(),(frame.distance.to_numpy()>threshold).astype(int)):
        raise ValueError('Score/prediction inconsistency')
    tables={'schema':SCHEMA,'source_provenance_sha256':hash_file(out/'provenance.json'),
            'observed_pairs':classification(frame,threshold),
            'equal_prior_50_50':classification(frame,threshold,True),
            'note':'Equal-prior metrics are standardized to a hypothetical 50/50 class prior, not deployment estimates'}
    if include_legacy_subset:
        genuine=frame[frame.label==0]; impostor=frame[frame.label==1]
        rng=random.Random(provenance['test_pair_seed'])
        chosen=rng.sample(range(len(impostor)),len(genuine))
        balanced=pd.concat([genuine,impostor.iloc[chosen]],ignore_index=True)
        balanced.to_csv(out/'legacy_balanced_pairs.csv',index=False,float_format='%.17g')
        tables['legacy_balanced_sample']=classification(balanced,threshold)
        tables['legacy_pair_seed']=provenance['test_pair_seed']
    write_json(out/'metrics_classification.json',tables)
    cm=np.zeros((2,2),dtype=int)
    np.add.at(cm,(frame.label.to_numpy(),frame.prediction_label.to_numpy()),1)
    pd.DataFrame(cm,index=['actual_genuine','actual_impostor'],
                 columns=['predicted_genuine','predicted_impostor']).to_csv(out/'confusion_counts.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,matrix,title in ((axes[0],cm,'Observed all-pairs counts'),
            (axes[1],np.array(tables['equal_prior_50_50']['confusion_mass_rows_actual_columns_predicted']),
             'Equal-prior confusion mass (not counts)')):
        ax.imshow(matrix,cmap='Blues')
        for i in range(2):
            for j in range(2):
                ax.text(j,i,f'{matrix[i,j]:.4f}' if ax is axes[1] else str(matrix[i,j]),ha='center',va='center')
        ax.set_xticks([0,1],['Genuine','Impostor']); ax.set_yticks([0,1],['Genuine','Impostor'])
        ax.set(xlabel='Predicted',ylabel='Actual',title=title)
    fig.tight_layout(); fig.savefig(out/'classification_confusion.png',dpi=200); plt.show()
    print(json.dumps(tables,indent=2,ensure_ascii=False))
    return tables
