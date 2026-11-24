import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram
from clustering import COLORS

CHART_LABELS={'01_histogram.png':'Histogram fitur','02_pencar_awal.png':'Diagram pencar',
 '03_pemilihan_K.png':'Evaluasi jumlah cluster','04_dendrogram.png':'Empat dendrogram',
 '05_profil_cluster.png':'Profil segmen','06_silhouette.png':'Silhouette anggota',
 '07_alokasi.png':'Alokasi profil ilustratif','08_stabilitas_eksternal.png':'Bootstrap dan mode kerja'}

def _png(fig):
    stream=io.BytesIO()
    try: fig.savefig(stream,format='png',dpi=230,bbox_inches='tight',facecolor='white')
    finally: plt.close(fig)
    return stream.getvalue()

def report_pngs(result):
    m=result['metadata'];t=result['tables'];part=m['bagian'];k=m['K'];n=m['n']
    features=m['variabel'];labels=m['label_variabel'];d=t['data_analisis']
    x=d[features].to_numpy(float);metrics=t['evaluasi_K'];profile=t['profil_cluster']
    cluster=result['cluster'];centers=result['centers'];sil=d.silhouette.to_numpy()
    dist=m['alokasi']['jarak'];trees=result['trees'];bootstrap=t['bootstrap']
    cross=t.get('validasi_eksternal_jumlah');packaged=[]
    with plt.rc_context(rc=matplotlib.rcParamsDefault):
        return _build(packaged,part,k,n,labels,d,x,metrics,profile,cluster,centers,sil,dist,trees,bootstrap,cross)

def _build(packaged,part,k,n,labels,d,x,metrics,profile,cluster,centers,sil,dist,trees,bootstrap,cross):
    # Gambar ilmiah memakai data pengamatan; warna hanya membedakan label cluster.
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2})
    fig,axs=plt.subplots(1,3,figsize=(10.5,2.6),layout='constrained')
    for j,ax in enumerate(axs):ax.hist(x[:,j],bins=9 if part=='A' else 20,color=COLORS[j],alpha=.85);ax.set(xlabel=labels[j],ylabel='Jumlah observasi')
    packaged.append(('01_histogram.png',CHART_LABELS['01_histogram.png'],_png(fig)))
    fig,axs=plt.subplots(1,3,figsize=(10.5,2.8),layout='constrained')
    for ax,(i,j) in zip(axs,[(0,1),(0,2),(1,2)]):
        ax.scatter(x[:,i],x[:,j],s=20 if part=='A' else 8,alpha=.7 if part=='A' else .3,color=COLORS[0]);ax.set(xlabel=labels[i],ylabel=labels[j])
    packaged.append(('02_pencar_awal.png',CHART_LABELS['02_pencar_awal.png'],_png(fig)))
    fig,axs=plt.subplots(2,2,figsize=(9.5,5.2),layout='constrained')
    for ax,(f,title) in zip(axs.ravel(),[('WCSS','Elbow: WCSS (lebih kecil)'),('silhouette','Silhouette (lebih besar)'),('CH','Calinski–Harabasz (lebih besar)'),('DB','Davies–Bouldin (lebih kecil)')]):
        ax.plot(metrics.K,metrics[f],'-o',color=COLORS[0]);ax.axvline(k,ls='--',c=COLORS[1]);ax.set(title=title,xlabel='K',xticks=range(2,7))
    packaged.append(('03_pemilihan_K.png',CHART_LABELS['03_pemilihan_K.png'],_png(fig)))
    fig,axs=plt.subplots(2,2,figsize=(10,6),layout='constrained')
    for ax,(method,tree) in zip(axs.ravel(),trees.items()):
        args={'labels':list(map(str,d.id)),'leaf_font_size':7} if part=='A' else {'truncate_mode':'lastp','p':16,'show_leaf_counts':True,'leaf_font_size':7}
        dendrogram(tree,ax=ax,**args);height=(tree[-k,2]+tree[-(k-1),2])/2;ax.axhline(height,color=COLORS[2],ls='--',lw=1);ax.set(title=method.capitalize(),ylabel='Jarak linkage',xlabel='ID pengguna' if part=='A' else 'Daun gabungan (jumlah anggota)')
    packaged.append(('04_dendrogram.png',CHART_LABELS['04_dendrogram.png'],_png(fig)))
    fig,axs=plt.subplots(1,2,figsize=(10,3),layout='constrained')
    for c in range(k):
        axs[0].plot(range(3),centers[c],'-o',color=COLORS[c],label=f'C{c+1} (n={np.sum(cluster==c)})')
        sub=cluster==c;axs[1].scatter(x[sub,0],x[sub,1],s=28 if part=='A' else 10,color=COLORS[c],alpha=.8 if part=='A' else .35,label=f'C{c+1}')
    axs[0].axhline(0,c='grey',lw=.8);axs[0].set(xticks=range(3),xticklabels=['Sesi','Durasi','Fitur'] if part=='A' else ['Pengalaman','ln(gaji)','Kepuasan'],ylabel='Rata-rata z-score',title='Profil pada ruang clustering');axs[0].legend(fontsize=8)
    axs[1].set(xlabel=labels[0],ylabel=labels[1],title='Proyeksi dua variabel (bukan seluruh jarak)');axs[1].legend(fontsize=8)
    packaged.append(('05_profil_cluster.png',CHART_LABELS['05_profil_cluster.png'],_png(fig)))
    fig,axs=plt.subplots(1,2,figsize=(10,3.5),layout='constrained');low=0
    for c in range(k):
        values=np.sort(sil[cluster==c]);axs[0].fill_betweenx(np.arange(low,low+len(values)),0,values,color=COLORS[c],alpha=.8);axs[0].text(-.16,low+len(values)/2,f'C{c+1}',fontsize=9);low+=len(values)+max(2,n//50)
    axs[0].axvline(sil.mean(),c='black',ls='--');axs[0].set(xlabel='Silhouette observasi',ylabel='Anggota diurut per cluster',title='Silhouette individual')
    axs[1].bar(range(1,k+1),profile.silhouette_mean,color=COLORS[:k]);axs[1].axhline(sil.mean(),c='black',ls='--');axs[1].set(xlabel='Cluster',ylabel='Rata-rata silhouette',xticks=range(1,k+1),title='Rata-rata per cluster')
    packaged.append(('06_silhouette.png',CHART_LABELS['06_silhouette.png'],_png(fig)))
    fig,ax=plt.subplots(figsize=(7.7,2.8),layout='constrained');ax.bar(range(1,k+1),dist,color=COLORS[:k]);ax.set(xlabel='Centroid cluster',ylabel='Jarak Euclid dalam z-score',xticks=range(1,k+1),title='Alokasi profil ilustratif baru')
    for i,v in enumerate(dist):ax.text(i+1,v+.02,f'{v:.3f}',ha='center')
    packaged.append(('07_alokasi.png',CHART_LABELS['07_alokasi.png'],_png(fig)))
    if part=='B' and len(bootstrap):
        fig,axs=plt.subplots(1,2,figsize=(9.7,3),layout='constrained');bs=pd.DataFrame(bootstrap);axs[0].hist(bs.ARI_semua,bins=15,color=COLORS[0]);axs[0].set(xlabel='ARI terhadap partisi utama',ylabel='Ulangan bootstrap',title='Kestabilan 100 bootstrap')
        (cross.div(cross.sum(axis=1),axis=0)*100).plot.bar(stacked=True,ax=axs[1],color=[COLORS[1],COLORS[0],COLORS[3]],rot=0);axs[1].set(xlabel='Cluster',ylabel='Persen dalam cluster',title='Validasi eksternal: mode kerja');axs[1].legend(fontsize=8)
        packaged.append(('08_stabilitas_eksternal.png',CHART_LABELS['08_stabilitas_eksternal.png'],_png(fig)))
    return packaged
