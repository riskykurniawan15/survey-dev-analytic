from __future__ import annotations
import argparse,hashlib,json,platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy,sklearn,matplotlib
from scipy.cluster.hierarchy import linkage,cut_tree,dendrogram
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score,silhouette_samples,calinski_harabasz_score,davies_bouldin_score,adjusted_rand_score
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
SEED=0
COLORS=['#197F86','#CE8A30','#B85762','#5475B5','#7F61A0','#697E4C']
DATA_A=[[4,14,2],[2,40,7],[8,7,3],[5,6,3],[5,7,3],[4,40,6],[4,34,9],[15,32,10],[3,45,8],[4,45,5],[4,49,7],[12,31,8],[12,37,10],[5,35,5],[12,30,9],[6,7,4],[5,6,2],[13,42,11],[4,23,6],[10,39,10],[6,15,3],[15,39,10],[5,11,2],[4,42,9],[5,44,7],[13,34,9],[6,17,9],[4,4,3],[8,14,4],[16,32,9]]

def load_data(part, people=None):
    if part=='A':
        d=pd.DataFrame(DATA_A,columns=['sesi','durasi','fitur']);d.insert(0,'id',np.arange(1,31))
        return d,['sesi','durasi','fitur'],['Sesi per minggu','Durasi sesi (menit)','Fitur digunakan'],pd.DataFrame([{'tahap':'Data Tabel 5.30','tersisa':30,'gugur_tahap':0}]),[8,20,6]
    from database import build_frames
    from regresi import prepare_data
    if people is None: people,_=build_frames()
    d,flow=prepare_data(people)
    # Sampel identik Tugas 4; YearsCode hanya merupakan syarat kelengkapan warisan.
    # Mode tidak masuk X dan hanya dipakai pada evaluasi eksternal.
    d=d[['work_exp','log_gaji','job_sat','comp_yearly','mode']].copy()
    d.insert(0,'id',np.arange(1,len(d)+1))
    return d,['work_exp','log_gaji','job_sat'],['Pengalaman kerja (tahun)','ln(gaji tahunan USD)','Kepuasan kerja (0–10)'],flow,[13,np.log(92812),8]

def ordered_model(x,k,part):
    scaler=StandardScaler();z=scaler.fit_transform(x)
    km=KMeans(n_clusters=k,n_init=100,random_state=SEED,max_iter=500).fit(z)
    order=np.argsort(km.cluster_centers_.sum(axis=1)) if part=='A' else np.argsort(km.cluster_centers_[:,0])
    remap=np.empty(k,dtype=int);remap[order]=np.arange(k)
    return scaler,z,km,remap[km.labels_],km.cluster_centers_[order]

def match_labels(reference,pred,k):
    cm=np.zeros((k,k),dtype=int)
    np.add.at(cm,(reference,pred),1)
    rows,cols=linear_sum_assignment(-cm)
    mapping=np.empty(k,dtype=int);mapping[cols]=rows
    return mapping[pred],mapping

def _run_analysis(people=None, part="B", stability=False):
    part=part.upper()
    if part not in {'A','B'}: raise ValueError('Bagian harus A atau B.')
    d,features,labels,flow,new=load_data(part,people)
    x=d[features].to_numpy(float);n=len(d);k=3 if part=='A' else 4
    if n < (30 if part=='A' else 100):
        raise ValueError('Clustering B memerlukan sedikitnya 100 kasus lengkap. Longgarkan filter sidebar.')
    if not np.isfinite(x).all() or np.any(x.std(axis=0)==0) or len(np.unique(x,axis=0))<6:
        raise ValueError('Ketiga fitur harus terisi, bervariasi, dan memiliki minimal enam profil unik.')
    scaler,z,km,cluster,centers=ordered_model(x,k,part)
    assert np.allclose(z.mean(axis=0),0,atol=1e-12) and np.allclose(z.std(axis=0),1)
    d['cluster']=cluster+1
    names=({1:'Ringkas dan fitur terbatas',2:'Mendalam dengan frekuensi rendah',3:'Aktif dan eksploratif'} if part=='A' else {1:'Gaji lebih rendah',2:'Pengalaman lebih singkat, relatif puas',3:'Kepuasan lebih rendah',4:'Pengalaman panjang, relatif puas'})
    if part=='B' and people is not None:
        names={c+1:f'Pengalaman {scaler.inverse_transform(centers)[c,0]:.1f} th; kepuasan {scaler.inverse_transform(centers)[c,2]:.1f}' for c in range(k)}
    d['segmen']=d.cluster.map(names)
    metrics=[]
    for kk in range(2,7):
        m=KMeans(n_clusters=kk,n_init=100,random_state=SEED,max_iter=500).fit(z)
        metrics.append({'K':kk,'WCSS':m.inertia_,'silhouette':silhouette_score(z,m.labels_),'CH':calinski_harabasz_score(z,m.labels_),'DB':davies_bouldin_score(z,m.labels_),'ukuran':','.join(map(str,sorted(np.bincount(m.labels_),reverse=True)))})
    metrics=pd.DataFrame(metrics);sil=silhouette_samples(z,cluster);d['silhouette']=sil
    assert np.all(np.diff(metrics.WCSS)<0)
    desc=d[features].describe().T;desc['sd_populasi']=x.std(axis=0);desc['varians_mentah']=x.var(axis=0)
    profile=[];indices=[];centroid_rows=[]
    for c in range(k):
        sub=d[d.cluster==c+1];row={'cluster':c+1,'segmen':names[c+1],'n':len(sub),'persen':len(sub)/n*100,'silhouette_mean':sub.silhouette.mean(),'silhouette_min':sub.silhouette.min(),'silhouette_negatif':int((sub.silhouette<0).sum())}
        idx={'cluster':c+1};cen={'cluster':c+1}
        for j,f in enumerate(features):
            row.update({f+'_mean':sub[f].mean(),f+'_sd':sub[f].std(ddof=1),f+'_median':sub[f].median(),f+'_min':sub[f].min(),f+'_max':sub[f].max()})
            idx[f]=100*sub[f].mean()/d[f].mean();cen[f]=centers[c,j]
        if part=='B':
            for suff,fun in [('mean','mean'),('sd','std'),('median','median')]:row['gaji_usd_'+suff]=getattr(sub.comp_yearly,fun)()
            row['gaji_geometrik']=np.exp(sub.log_gaji.mean())
            idx['gaji_geometrik']=100*np.exp(sub.log_gaji.mean())/np.exp(d.log_gaji.mean())
        profile.append(row);indices.append(idx);centroid_rows.append(cen)
    profile=pd.DataFrame(profile);indices=pd.DataFrame(indices)
    hierarchy=[];hier_labels={};trees={}
    for method in ['single','complete','average','ward']:
        tree=linkage(z,method=method,metric='euclidean');trees[method]=tree
        hc=cut_tree(tree,n_clusters=[k]).ravel();hier_labels[method]=hc
        hierarchy.append({'metode':method,'K':len(np.unique(hc)),'ukuran':','.join(map(str,sorted(np.bincount(hc),reverse=True))),'ARI_vs_Kmeans':adjusted_rand_score(cluster,hc),'silhouette':silhouette_score(z,hc)})
    hierarchy=pd.DataFrame(hierarchy)
    raw=KMeans(n_clusters=k,n_init=100,random_state=SEED,max_iter=500).fit(x)
    raw_ari=adjusted_rand_score(cluster,raw.labels_)
    raw_comp=pd.DataFrame([{'ruang':'Z-score','WCSS':km.inertia_,'silhouette_di_Z':sil.mean(),'silhouette_ruang_sendiri':sil.mean(),'ukuran':','.join(map(str,profile.n)),'ARI_vs_Z':1.0},
        {'ruang':'Tanpa z-score','WCSS':raw.inertia_,'silhouette_di_Z':silhouette_score(z,raw.labels_),'silhouette_ruang_sendiri':silhouette_score(x,raw.labels_),'ukuran':','.join(map(str,sorted(np.bincount(raw.labels_),reverse=True))),'ARI_vs_Z':raw_ari}])
    dominance=pd.DataFrame(x.var(axis=0)/x.var(axis=0).sum(),index=features,columns=['proporsi_varians_mentah'])
    new_z=scaler.transform(np.array(new).reshape(1,-1));dist=np.linalg.norm(centers-new_z,axis=1);best=int(np.argmin(dist));order=np.argsort(dist)
    empirical=np.linalg.norm(z[cluster==best]-centers[best],axis=1)
    allocation={'input':dict(zip(features,map(float,new))),'input_baku':new_z[0].tolist(),'cluster':best+1,'segmen':names[best+1],'jarak':dist.tolist(),'margin_relatif':float((dist[order[1]]-dist[order[0]])/dist[order[1]]),'persentil_jarak_dalam_cluster':float(np.mean(empirical<=dist[best])*100),'q95_jarak_cluster':float(np.quantile(empirical,.95)),'di_dalam_q95':bool(dist[best]<=np.quantile(empirical,.95))}
    # Ulangan seed menggunakan n_init besar yang sama dengan model utama.
    seeds=[]
    for seed in range(30 if stability else 0):
        m=KMeans(n_clusters=k,n_init=100,random_state=seed,max_iter=500).fit(z)
        seeds.append({'seed':seed,'ARI':adjusted_rand_score(cluster,m.labels_),'WCSS':m.inertia_})
    seedtable=pd.DataFrame(seeds,columns=["seed","ARI","WCSS"])
    bootstrap=[];jaccard=[];new_votes=[];bootstrap_models=[]
    # B menambah bootstrap: fit scaler pada setiap resampel, kemudian prediksi
    # semua observasi asli dan subset out-of-bag. Tidak memuat variabel eksternal.
    if part=='B' and stability:
        rng=np.random.default_rng(2026)
        for rep in range(100):
            ix=rng.integers(0,n,n);oob=np.ones(n,dtype=bool);oob[np.unique(ix)]=False
            sc=StandardScaler().fit(x[ix]);bz=sc.transform(x[ix])
            bm=KMeans(n_clusters=k,n_init=50,random_state=rep,max_iter=500).fit(bz)
            pred=bm.predict(sc.transform(x));aligned,mapping=match_labels(cluster,pred,k)
            bootstrap.append({'ulangan':rep+1,'ARI_semua':adjusted_rand_score(cluster,pred),'ARI_OOB':adjusted_rand_score(cluster[oob],pred[oob]),'n_OOB':int(oob.sum())})
            for c in range(k):
                a=cluster==c;b=aligned==c;jaccard.append({'ulangan':rep+1,'cluster':c+1,'jaccard':np.sum(a&b)/np.sum(a|b)})
            bootstrap_models.append((sc,bm,mapping))
            new_votes.append(int(mapping[bm.predict(sc.transform(np.array(new).reshape(1,-1)))[0]])+1)
        allocation['bootstrap_frekuensi_segmen']=pd.Series(new_votes).value_counts().sort_index().to_dict()
    external=None;cross=pd.DataFrame()
    if part=='B':
        cross=pd.crosstab(d.cluster,d['mode']).reindex(columns=['Kantor','Hybrid','Remote'],fill_value=0)
        observed=cross.loc[:,cross.sum(axis=0)>0]
        if observed.shape[1]>=2:
            chi,p,dof,expected=chi2_contingency(observed,correction=False)
            v=np.sqrt(chi/(n*min(observed.shape[0]-1,observed.shape[1]-1)))
            external={'chi2':float(chi),'df':int(dof),'p':float(p),'cramers_v':float(v),'expected_min':float(expected.min()),'expected_under5':int((expected<5).sum()),'n':n}
    tables={'data_analisis':d,'alur_sampel':flow,'deskriptif':desc,'korelasi':d[features].corr(),'evaluasi_K':metrics,'profil_cluster':profile,'indeks_profil':indices,'centroid_baku':pd.DataFrame(centroid_rows),'perbandingan_hierarki':hierarchy,'perbandingan_standardisasi':raw_comp,'kestabilan_seed':seedtable,'bootstrap':pd.DataFrame(bootstrap),'jaccard_bootstrap':pd.DataFrame(jaccard)}
    tables['dominasi_skala']=dominance
    scale=pd.DataFrame({'variabel':features,'mean':scaler.mean_,'sd_populasi':scaler.scale_})
    tables['parameter_standardisasi']=scale
    if part=='B':
        tables['validasi_eksternal_jumlah']=cross
        tables['validasi_eksternal_persen']=cross.div(cross.sum(axis=1),axis=0)*100
    summary={'bagian':part,'n':n,'K':k,'variabel':features,'label_variabel':labels,'nama_segmen':names,'silhouette':float(sil.mean()),'silhouette_negatif':int((sil<0).sum()),'ARI_tanpa_standardisasi':float(raw_ari),'alokasi':allocation,'kestabilan_seed':{'n':len(seedtable),'min_ARI':float(seedtable.ARI.min()) if stability else None,'mean_ARI':float(seedtable.ARI.mean()) if stability else None},'validasi_eksternal':external,'ward_merge_akhir':trees['ward'][-8:,2].tolist(),'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'matplotlib':matplotlib.__version__,'random_state':SEED,'n_init':100,'data_sumber_sha256':hashlib.sha256((ROOT/'so_dev_survey.csv').read_bytes()).hexdigest() if part=='B' else hashlib.sha256(d[['id']+features].to_csv(index=False).encode('utf-8')).hexdigest()}
    if bootstrap:
        bs=pd.DataFrame(bootstrap);jc=pd.DataFrame(jaccard)
        summary['bootstrap']={'n':100,'mean_ARI':bs.ARI_semua.mean(),'min_ARI':bs.ARI_semua.min(),'q025_ARI':bs.ARI_semua.quantile(.025),'q975_ARI':bs.ARI_semua.quantile(.975),'mean_ARI_OOB':bs.ARI_OOB.mean(),'proporsi_ARI_bawah_09':(bs.ARI_semua<.9).mean(),'jaccard_per_cluster':jc.groupby('cluster').jaccard.mean().to_dict()}
    summary['kebijakan_K']='K referensi laporan; evaluasi ulang indikator pada sampel terfilter.'
    summary['data_analisis_sha256']=hashlib.sha256(d[['id']+features].to_csv(index=False).encode()).hexdigest()
    return {'metadata':summary,'tables':tables,'trees':trees,'z':z,'centers':centers,
            'scaler':scaler,'cluster':cluster,'bootstrap_models':bootstrap_models}


def run_analysis(people=None, part='B', stability=False):
    with threadpool_limits(limits=1):
        return _run_analysis(people,part,stability)


def allocate_profile(result, values):
    values=np.asarray(values,dtype=float)
    if values.shape!=(3,) or not np.isfinite(values).all():
        raise ValueError('Profil harus berisi tiga angka yang terisi.')
    if result['metadata']['bagian']=='B' and (values[0]<0 or not 0<=values[2]<=10):
        raise ValueError('Pengalaman harus nonnegatif dan kepuasan antara 0 dan 10.')
    z=result['scaler'].transform(values.reshape(1,-1))[0]
    distances=np.linalg.norm(result['centers']-z,axis=1)
    order=np.argsort(distances);best=int(order[0])
    empirical=np.linalg.norm(result['z'][result['cluster']==best]-result['centers'][best],axis=1)
    q95=float(np.quantile(empirical,.95))
    margin=float((distances[order[1]]-distances[order[0]])/distances[order[1]]) if distances[order[1]] else 0.
    votes=[]
    for sc,model,mapping in result['bootstrap_models']:
        votes.append(int(mapping[model.predict(sc.transform(values.reshape(1,-1)))[0]])+1)
    return {'cluster':best+1,'jarak':distances.tolist(),'input_baku':z.tolist(),
            'margin_relatif':margin,'q95_jarak_cluster':q95,'di_dalam_q95':bool(distances[best]<=q95),
            'persentil_jarak_dalam_cluster':float(np.mean(empirical<=distances[best])*100),
            'bootstrap_frekuensi_segmen':pd.Series(votes,dtype=int).value_counts().sort_index().to_dict()}


def export_analysis(part='B', output=None, stability=True):
    from gambar_clustering import report_pngs
    result=run_analysis(part=part,stability=stability)
    part=result['metadata']['bagian']
    destination=Path(output) if output else ROOT/'laporan/clustering'/part
    out=destination/'hasil';figdir=destination/'laporan/gambar'
    out.mkdir(parents=True,exist_ok=True);figdir.mkdir(parents=True,exist_ok=True)
    indexed={'deskriptif','korelasi','dominasi_skala','validasi_eksternal_jumlah','validasi_eksternal_persen'}
    for name,table in result['tables'].items():
        if len(table): table.to_csv(out/f'{name}.csv',index=name in indexed)
    if part=='A': result['tables']['data_analisis'][['id']+result['metadata']['variabel']].to_csv(destination/'pengguna.csv',index=False)
    (out/'ringkasan.json').write_text(json.dumps(result['metadata'],ensure_ascii=False,indent=2),encoding='utf-8')
    for filename,_,data in report_pngs(result): (figdir/filename).write_bytes(data)
    return result['metadata']


def main():
    parser=argparse.ArgumentParser(description='Ekspor clustering dan grafik Tugas 5.')
    parser.add_argument('--bagian',choices=['A','B'],default='B')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--tanpa-stabilitas',action='store_true')
    args=parser.parse_args()
    print(json.dumps(export_analysis(args.bagian,args.output,not args.tanpa_stabilitas),ensure_ascii=False,indent=2))


if __name__=='__main__': main()
