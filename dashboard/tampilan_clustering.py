import io
import json
import zipfile

import numpy as np
import plotly.express as px
import streamlit as st

from clustering import allocate_profile, run_analysis
from database import CSV_PATH
from gambar_clustering import report_pngs


@st.cache_data(show_spinner=False, max_entries=8)
def compute(people, part, stability, source_version):
    return run_analysis(people, part, stability)


@st.cache_data(show_spinner=False, max_entries=4)
def pngs(people, part, stability, source_version):
    return report_pngs(compute(people, part, stability, source_version))


def result_zip(result, pictures):
    buffer=io.BytesIO()
    indexed={'deskriptif','korelasi','dominasi_skala','validasi_eksternal_jumlah','validasi_eksternal_persen'}
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as archive:
        for name,table in result['tables'].items():
            if len(table): archive.writestr(f'hasil/{name}.csv',table.to_csv(index=name in indexed))
        archive.writestr('hasil/ringkasan.json',json.dumps(result['metadata'],ensure_ascii=False,indent=2))
        for filename,_,data in pictures: archive.writestr(f'gambar/{filename}',data)
    return buffer.getvalue()


def render_clustering(filtered):
    st.subheader('Clustering dan segmentasi — Tugas 5')
    st.caption('Kelanjutan Tugas 1–4: pengalaman, kompensasi, dan kepuasan menjadi tiga fitur segmentasi. Mode kerja dipakai sebagai pembanding eksternal.')
    source=st.selectbox('Sumber clustering',[
        'B — Survei, sampel laporan tanpa filter',
        'B — Survei, mengikuti filter sidebar',
        'A — 30 pengguna ilustratif Materi 5',
    ],key='cluster_source')
    part='A' if source.startswith('A') else 'B'
    use_filters='mengikuti' in source
    people=filtered if use_filters else None
    source_version=CSV_PATH.stat().st_mtime_ns if part=='B' else 0
    if part=='A':
        st.caption('Data ilustratif Bagian A terpisah dari survei. Filter sidebar tidak diterapkan.')
    elif not use_filters:
        st.caption('Sampel ini mengikuti laporan: 995 kasus lengkap pada CSV saat laporan dibuat. Filter sidebar tidak diterapkan.')
    else:
        st.caption('Filter diterapkan sebelum seleksi kasus lengkap. Angka dan label deskriptif dapat berbeda dari laporan. K referensi tetap 4; periksa ulang indikator K pada sampel ini.')
    if not st.toggle('Tampilkan analisis clustering',key='cluster_enabled'):
        st.info('Aktifkan untuk menghitung segmentasi, melihat grafik, dan mengunduh hasil.')
        return
    stability=st.checkbox('Jalankan kestabilan: 30 seed dan 100 bootstrap untuk B',key='cluster_stability')
    try:
        with st.spinner('Menghitung segmentasi dan validasi…'):
            r=compute(people,part,stability,source_version)
    except (ValueError, np.linalg.LinAlgError) as exc:
        st.info(str(exc));return
    m=r['metadata'];t=r['tables'];d=t['data_analisis'];p=t['profil_cluster']
    a,b,c,e=st.columns(4)
    a.metric('Kasus lengkap',m['n']);b.metric('Cluster referensi',m['K'])
    c.metric('Silhouette',f"{m['silhouette']:.3f}");e.metric('Silhouette negatif',m['silhouette_negatif'])
    st.caption('Z-score dengan SD populasi; K-means++, n_init 100, seed 0. Silhouette negatif menunjukkan anggota dekat batas; anggota tetap disertakan.')
    st.markdown('**Pemilihan K dan profil segmen**')
    st.dataframe(t['evaluasi_K'],hide_index=True,width='stretch')
    if int(t['evaluasi_K'].loc[t['evaluasi_K'].silhouette.idxmax(),'K']) != m['K']:
        st.warning('K dengan silhouette tertinggi berbeda dari K laporan. Evaluasi elbow, CH, DB, Ward, dan kegunaan profil sebelum menetapkan segmentasi baru.')
    cols=['cluster','segmen','n','persen']+[v+'_mean' for v in m['variabel']]
    if part=='B': cols+=['gaji_geometrik']
    st.dataframe(p[cols],hide_index=True,width='stretch')
    fig=px.scatter(d,x=m['variabel'][0],y=m['variabel'][1],color=d.cluster.map(lambda c:f'C{c}'),
        opacity=.45,labels={m['variabel'][0]:m['label_variabel'][0],m['variabel'][1]:m['label_variabel'][1],'color':'Cluster'},
        title='Proyeksi dua fitur; jarak model tetap memakai tiga fitur')
    st.plotly_chart(fig,width='stretch')
    with st.expander('Alur sampel, korelasi, indeks profil, dan perbandingan algoritma'):
        for name,label in [('alur_sampel','Alur kasus lengkap'),('deskriptif','Statistik deskriptif'),('korelasi','Korelasi Pearson'),
                           ('indeks_profil','Indeks profil (keseluruhan = 100)'),('perbandingan_hierarki','Empat linkage hierarkis'),
                           ('perbandingan_standardisasi','Dengan dan tanpa z-score')]:
            st.write(label);st.dataframe(t[name],width='stretch')
        st.caption('Indeks log_gaji adalah rasio nilai log; baca indeks gaji_geometrik untuk perbandingan kompensasi USD. Silhouette antar-ruang dan WCSS antar-skala tidak dibandingkan langsung.')
    ext=m['validasi_eksternal']
    if part=='B':
        st.markdown('**Validasi eksternal: mode kerja**')
        st.dataframe(t['validasi_eksternal_jumlah'],width='stretch')
        if ext:
            st.write(f"Chi-kuadrat ({ext['df']}) = {ext['chi2']:.3f}; p = {ext['p']:.3g}; Cramér V = {ext['cramers_v']:.3f}.")
            if ext['expected_under5']:
                st.warning('Ada frekuensi harapan di bawah 5; pendekatan chi-kuadrat perlu kehati-hatian pada filter ini.')
        else: st.info('Uji asosiasi memerlukan sedikitnya dua mode kerja yang teramati.')
        st.caption('Mode tidak masuk pembentukan cluster maupun pemilihan K. Asosiasi pada kohor yang sama bukan akurasi, validasi independen, atau bukti kausal.')
    if stability:
        seed=m['kestabilan_seed']
        st.write(f"30 seed: ARI minimum {seed['min_ARI']:.4f}; rata-rata {seed['mean_ARI']:.4f}.")
        if part=='B':
            bs=m['bootstrap']
            st.write(f"100 bootstrap: ARI rata-rata {bs['mean_ARI']:.3f}; persentil empiris 2,5–97,5% {bs['q025_ARI']:.3f}–{bs['q975_ARI']:.3f}; rata-rata OOB {bs['mean_ARI_OOB']:.3f}.")
            st.caption('Scaler di-fit ulang pada tiap resampel. Persentil bootstrap merangkum kestabilan, bukan interval kepercayaan parameter populasi.')
    else: st.caption('Uji seed dan bootstrap belum dijalankan. Aktifkan opsi kestabilan untuk hasil lengkap sesuai laporan.')
    st.markdown('**Alokasi profil baru**')
    left,middle,right=st.columns(3)
    if part=='B':
        exp=left.number_input('Pengalaman kerja (tahun)',min_value=0.,value=13.,step=1.,key='cluster_exp')
        salary=middle.number_input('Gaji tahunan (USD)',min_value=1000.,value=92812.,step=1000.,key='cluster_salary')
        satisfaction=right.number_input('Kepuasan (0–10)',min_value=0.,max_value=10.,value=8.,step=1.,key='cluster_sat')
        values=[exp,np.log(salary),satisfaction]
    else:
        values=[left.number_input('Sesi per minggu',min_value=0.,value=8.,key='cluster_sessions'),
                middle.number_input('Durasi sesi (menit)',min_value=0.,value=20.,key='cluster_duration'),
                right.number_input('Jumlah fitur',min_value=0.,value=6.,key='cluster_features')]
    alloc=allocate_profile(r,values)
    st.write(f"Centroid terdekat: C{alloc['cluster']}; margin jarak relatif {alloc['margin_relatif']:.1%}.")
    if not alloc['di_dalam_q95'] or alloc['margin_relatif']<.15:
        st.warning('Alokasi dekat batas atau jauh dari anggota segmennya. Tinjau profil sebelum menggunakannya.')
    st.plotly_chart(px.bar(x=[f'C{i+1}' for i in range(m['K'])],y=alloc['jarak'],
                         labels={'x':'Centroid','y':'Jarak Euclid ruang Z'},title='Jarak profil yang dimasukkan'),width='stretch')
    if alloc['bootstrap_frekuensi_segmen']: st.write('Frekuensi alokasi pada bootstrap:',alloc['bootstrap_frekuensi_segmen'])
    st.caption('Margin dan frekuensi bootstrap bukan probabilitas keanggotaan populasi. JobSat adalah fitur, sehingga model tidak memprediksi kepuasan yang belum diukur.')
    st.download_button('Unduh alokasi profil JSON',json.dumps(alloc,ensure_ascii=False,indent=2),
                       file_name=f'clustering_{part}_alokasi.json',mime='application/json')
    with st.expander('Gambar laporan, CSV, dan unduh seluruh hasil'):
        pictures=pngs(people,part,stability,source_version)
        st.caption('Generator gambar yang sama dipakai saat mengekspor laporan. Gambar alokasi PNG memakai profil ilustratif baku; grafik di atas mengikuti input Anda.')
        for filename,label,data in pictures:
            st.image(data,caption=label,width='stretch')
            st.download_button(f'Unduh {label}',data,file_name=filename,mime='image/png',key=f'clustering_{filename}')
        st.caption('Arsip mencakup baris anggota dengan ID lokal. Simpan sebagai bahan kerja; gunakan tabel agregat saat membagikan hasil.')
        st.download_button('Unduh hasil clustering dan grafik (ZIP)',result_zip(r,pictures),
                           file_name=f'tugas5_{part}_clustering.zip',mime='application/zip')
