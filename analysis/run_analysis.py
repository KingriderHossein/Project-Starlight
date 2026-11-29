"""Starlight SDSS17 analysis v1.0.0. Run from repository root.
Uses the submitted PCA and GNB; NumPy provides an independent numerical check.
"""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, recall_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from submission.starter_code import CustomPCA, GaussianNaiveBayes, standardize

FEATURES = ['alpha', 'delta', 'u', 'g', 'r', 'i', 'z', 'redshift']
CLASSES = ['GALAXY', 'QSO', 'STAR']
SEED = 42
EXPECTED_CSV_SHA = 'faefcad9b950309282024dd351289ee14ae30f65a7b2ef32c9fa442da9dbe585'

# A01 - input and audit

def load_data(path):
    if path.suffix.lower() == '.zip':
        with ZipFile(path) as archive:
            raw = archive.read('star_classification.csv')
    else:
        raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_CSV_SHA:
        raise ValueError(f'Unexpected CSV checksum: {digest}')
    frame = pd.read_csv(BytesIO(raw), dtype={'obj_ID': 'string', 'spec_obj_ID': 'string'})
    counts = frame['class'].value_counts().to_dict()
    audit = {'csv_sha256': digest, 'rows': len(frame), 'columns': len(frame.columns),
             'class_counts': counts, 'missing_cells': int(frame.isna().sum().sum()),
             'duplicate_rows': int(frame.duplicated().sum()),
             'duplicate_obj_id': int(frame['obj_ID'].duplicated().sum()),
             'duplicate_spec_id': int(frame['spec_obj_ID'].duplicated().sum()),
             'conflicting_obj_groups': int(frame.groupby('obj_ID')['class'].nunique().gt(1).sum()),
             'different_coord_obj_groups': int(frame.groupby('obj_ID')[['alpha','delta']].nunique().max(axis=1).gt(1).sum()),
             'sentinel_by_feature': {f: int((frame[f] == -9999).sum()) for f in FEATURES}}
    invalid = (~np.isfinite(frame[FEATURES].to_numpy())).any(axis=1) | (frame[FEATURES] == -9999).any(axis=1)
    audit['invalid_rows'] = int(invalid.sum())
    audit['invalid_classes'] = frame.loc[invalid,'class'].value_counts().to_dict()
    # Group exact CSV identifier strings, rather than cast 19-digit identifiers to float.
    clean = frame.loc[~invalid].drop_duplicates().reset_index(drop=True)
    if clean['obj_ID'].isna().any() or not set(clean['class']) == set(CLASSES):
        raise ValueError('Invalid identifiers or labels')
    audit['clean_rows'] = len(clean)
    return clean, audit

# A02 - fixed group-disjoint holdout and training-only preprocessing

def prepare(clean):
    x = clean[FEATURES].to_numpy(dtype=float)
    y = clean['class'].to_numpy()
    groups = clean['obj_ID'].to_numpy(dtype=str)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train, test = next(splitter.split(x,y,groups))
    overlap = len(set(groups[train]) & set(groups[test]))
    assert overlap == 0 and len(train)+len(test) == len(clean)
    raw_train, raw_test = x[train], x[test]
    train_std, test_std = map(np.asarray, standardize(raw_train.tolist(),raw_test.tolist()))
    mean, std = raw_train.mean(axis=0), raw_train.std(axis=0,ddof=0)
    std_error = float(max(np.max(abs(train_std-(raw_train-mean)/std)), np.max(abs(test_std-(raw_test-mean)/std))))
    assert std_error < 1e-10
    split = {'seed': SEED, 'n_train': len(train), 'n_test': len(test), 'overlap_groups': overlap,
             'train_groups': len(set(groups[train])), 'test_groups': len(set(groups[test])),
             'train_counts': {c: int(sum(y[train]==c)) for c in CLASSES},
             'test_counts': {c: int(sum(y[test]==c)) for c in CLASSES},
             'split_sha256': hashlib.sha256(np.asarray(test,dtype='<i8').tobytes()).hexdigest(),
             'train_mean': mean.tolist(), 'train_std': std.tolist(), 'standardization_max_difference': std_error}
    return train_std, test_std, y[train], y[test], split

# A03 - PCA and independent reference

def fit_pca(train,test):
    pca = CustomPCA(len(FEATURES)).fit(train.tolist())
    values, w = np.array(pca.all_eigenvalues), np.array(pca.components)
    cov = train.T @ train / (len(train)-1)
    ref, _ = np.linalg.eigh(cov)
    residual = float(np.max(abs(cov@w-w*values)))
    orthogonality = float(np.max(abs(w.T@w-np.eye(len(values)))))
    eigen_difference = float(np.max(abs(values-ref[::-1])))
    assert max(residual, orthogonality, eigen_difference) < 1e-9
    ztr, zte = train@w, test@w
    # Check actual submitted transform as well, over every row.
    projection_difference = float(max(np.max(abs(ztr-np.asarray(pca.transform(train.tolist())))),
                                      np.max(abs(zte-np.asarray(pca.transform(test.tolist()))))))
    assert projection_difference < 1e-9
    ratios = values/values.sum()
    cum = np.cumsum(ratios)
    # Max distance above the normalized scree chord, fixed before test evaluation.
    x = np.linspace(0,1,len(values))
    yn = (values-values[-1])/(values[0]-values[-1])
    elbow = int(np.argmax((1-x)-yn)+1)
    info = {'eigenvalues': values.tolist(), 'ratios': ratios.tolist(), 'cumulative': cum.tolist(),
            'elbow_k': elbow, 'k90': int(np.searchsorted(cum,.90)+1), 'k95': int(np.searchsorted(cum,.95)+1),
            'eigen_max_difference': eigen_difference, 'eigen_residual_max': residual,
            'orthogonality_max_error': orthogonality, 'projection_max_difference': projection_difference,
            'loadings': w.tolist(), 'correlation_loadings': (w*np.sqrt(values*(len(train)-1)/len(train))).tolist()}
    return values,w,ztr,zte,info

# A04 - covariance/conditional correlation diagnostics

def off_diagonal_mean_abs(x):
    r = np.corrcoef(x,rowvar=False)
    return float(np.mean(abs(r[np.triu_indices_from(r,1)])))


def dependence(train,ztr,y):
    info = {'global': {'raw': off_diagonal_mean_abs(train), 'pca': off_diagonal_mean_abs(ztr)}}
    for c in CLASSES:
        mask = y==c
        info[c] = {'raw': off_diagonal_mean_abs(train[mask]), 'pca': off_diagonal_mean_abs(ztr[mask])}
    return info

# A05 - custom Gaussian NB and independent vectorized reference

def evaluate_nb(train,test,ytrain,ytest,uniform=False):
    model = GaussianNaiveBayes().fit(train.tolist(),ytrain.tolist())
    if uniform:
        model.priors = {c: 1/len(CLASSES) for c in CLASSES}
    # Score every test example with the actual submitted implementation.
    pred = np.array(model.predict(test.tolist()))
    ref_scores = []
    for c in CLASSES:
        rows=train[ytrain==c]
        mu, var = rows.mean(axis=0), rows.var(axis=0,ddof=0)+1e-9
        prior=1/len(CLASSES) if uniform else len(rows)/len(train)
        ref_scores.append(np.log(prior)-.5*np.sum(np.log(2*np.pi*var)+(test-mu)**2/var,axis=1))
    ref=np.array(CLASSES)[np.argmax(np.column_stack(ref_scores),axis=1)]
    disagreements=int(np.sum(pred!=ref))
    assert disagreements == 0
    return {'accuracy': float(accuracy_score(ytest,pred)), 'macro_f1': float(f1_score(ytest,pred,labels=CLASSES,average='macro',zero_division=0)),
            'recall': dict(zip(CLASSES,recall_score(ytest,pred,labels=CLASSES,average=None,zero_division=0).tolist())),
            'confusion': confusion_matrix(ytest,pred,labels=CLASSES).tolist(), 'reference_disagreements': disagreements}


def sweep(train,w,values,ztr,zte,ytrain,ytest):
    rows=[]
    for k in range(1,len(FEATURES)+1):
        empirical=evaluate_nb(ztr[:,:k],zte[:,:k],ytrain,ytest)
        uniform=evaluate_nb(ztr[:,:k],zte[:,:k],ytrain,ytest,uniform=True)
        msre=float(np.mean((train-ztr[:,:k]@w[:,:k].T)**2))
        spectral=float(np.sum(values[k:])*(len(train)-1)/(len(train)*len(FEATURES)))
        assert abs(msre-spectral)<1e-10
        rows.append({'k': k, 'train_msre': msre, 'spectral_msre': spectral,
                     'explained_pct':float(sum(values[:k])/sum(values)*100),
                     'empirical':empirical,'uniform':uniform})
    return rows

# A06 - figures and machine-readable evidence

def figures(result,out):
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})
    ks=np.arange(1,9); rows=result['sweep']; p=result['pca']
    def save(fig,name):
        fig.savefig(out/(name+'.png'),dpi=160,bbox_inches='tight',facecolor='white'); plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(9,3.1),layout='constrained')
    ax[0].plot(ks,p['eigenvalues'],'o-'); ax[0].axvline(p['elbow_k'],ls='--',color='gray',label='Elbow'); ax[0].legend(); ax[0].set(ylabel='Eigenvalue',xlabel='Principal component',title='Scree plot',xticks=ks)
    ax[1].plot(ks,100*np.array(p['cumulative']),'o-'); ax[1].axhline(90,ls='--',color='gray'); ax[1].axhline(95,ls=':',color='gray'); ax[1].set(ylabel='Cumulative variance (%)',xlabel='k',title='Explained variance',xticks=ks,ylim=(0,105)); save(fig,'01_variance')
    fig,ax=plt.subplots(figsize=(5,4),layout='constrained'); arr=np.asarray(p['loadings'])[:,:2]; im=ax.imshow(arr,cmap='RdBu_r',vmin=-1,vmax=1,aspect='auto'); ax.set(yticks=range(8),yticklabels=FEATURES,xticks=[0,1],xticklabels=['PC1','PC2'],title='Eigenvector coefficients');
    for i in range(8):
        for j in range(2): ax.text(j,i,f'{arr[i,j]:+.3f}',ha='center',va='center',color='white' if abs(arr[i,j])>.58 else 'black')
    fig.colorbar(im,ax=ax,shrink=.85); save(fig,'02_loadings')
    fig,ax=plt.subplots(1,2,figsize=(9,3.2),layout='constrained'); ax[0].plot(ks,[r['train_msre'] for r in rows],'o-'); ax[0].set(xlabel='k',ylabel='Training MSRE',xticks=ks,title='Reconstruction error');
    for key,label,sty in [('accuracy','Accuracy','o-'),('macro_f1','Macro-F1','s-')]: ax[1].plot(ks,[r['empirical'][key] for r in rows],sty,label=label)
    ax[1].set(xlabel='k',ylabel='Held-out score',xticks=ks,ylim=(0,1),title='Classification'); ax[1].legend(); save(fig,'03_tradeoff')
    fig,axes=plt.subplots(2,4,figsize=(10,5.2),layout='constrained');
    for ax,row in zip(axes.ravel(),rows):
        mat=np.array(row['empirical']['confusion']); frac=mat/mat.sum(axis=1,keepdims=True); ax.imshow(frac,cmap='Blues',vmin=0,vmax=1); ax.set(title=f"k={row['k']}",xticks=range(3),yticks=range(3),xticklabels=['G','Q','S'],yticklabels=['G','Q','S']);
        for i in range(3):
            for j in range(3): ax.text(j,i,str(mat[i,j]),ha='center',va='center',fontsize=8,color='white' if frac[i,j]>.55 else 'black')
    fig.supxlabel('Predicted class (G=GALAXY, Q=QSO, S=STAR)'); fig.supylabel('True class'); save(fig,'04_confusion')
    fig,axes=plt.subplots(1,3,figsize=(9.3,3),layout='constrained',sharey=True)
    for ax,c in zip(axes,CLASSES):
        for pri,style in [('empirical','o-'),('uniform','s--')]: ax.plot(ks,[r[pri]['recall'][c] for r in rows],style,label=pri)
        ax.set(title=c,xticks=ks,xlabel='k',ylim=(0,1))
    axes[0].set_ylabel('Recall'); axes[-1].legend(fontsize=8); save(fig,'05_priors')
    fig,ax=plt.subplots(figsize=(7,3.2),layout='constrained'); labels=['global']+CLASSES; pos=np.arange(4); ax.bar(pos-.18,[result['dependence'][c]['raw'] for c in labels],.36,label='Raw standardized'); ax.bar(pos+.18,[result['dependence'][c]['pca'] for c in labels],.36,label='PCA (k=8)'); ax.set(xticks=pos,xticklabels=labels,ylabel='Mean |off-diagonal correlation|',ylim=(0,1)); ax.legend(); save(fig,'06_dependence')


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--data',type=Path,required=True); parser.add_argument('--out',type=Path,default=ROOT); args=parser.parse_args()
    clean,audit=load_data(args.data); train,test,ytrain,ytest,split=prepare(clean)
    values,w,ztr,zte,pca=fit_pca(train,test)
    result={'version':'1.0.0','environment':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scikit-learn':sklearn.__version__,'matplotlib':matplotlib.__version__},'features':FEATURES,'classes':CLASSES,'audit':audit,'split':split,'pca':pca,'dependence':dependence(train,ztr,ytrain),'raw_baseline':evaluate_nb(train,test,ytrain,ytest),'sweep':sweep(train,w,values,ztr,zte,ytrain,ytest)}
    out=args.out; (out/'results').mkdir(parents=True,exist_ok=True)
    (out/'results'/'analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    flat=[]
    for r in result['sweep']:
        flat.append({'k':r['k'],'explained_pct':r['explained_pct'],'train_msre':r['train_msre'],**{f'{p}_{m}':r[p][m] for p in ('empirical','uniform') for m in ('accuracy','macro_f1')},**{f'{p}_recall_{c}':r[p]['recall'][c] for p in ('empirical','uniform') for c in CLASSES}})
    pd.DataFrame(flat).to_csv(out/'results'/'metrics.csv',index=False)
    pd.DataFrame(pca['loadings'],index=FEATURES,columns=[f'PC{k}' for k in range(1,9)]).to_csv(out/'results'/'loadings.csv',index_label='feature')
    figures(result,out/'figures')
    print(json.dumps({'audit':audit,'split':split,'pca':pca,'dependence':result['dependence'],'raw_baseline':result['raw_baseline'],'sweep':result['sweep']},indent=1))

if __name__=='__main__':
    main()
