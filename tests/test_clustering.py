from pathlib import Path
import io
import sys
import unittest
import zipfile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'dashboard'))
from clustering import allocate_profile, run_analysis
from database import build_frames
from gambar_clustering import report_pngs
from tampilan_clustering import result_zip


class ClusteringIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=run_analysis(part='A')
        cls.b=run_analysis(part='B',stability=True)
        cls.people,_=build_frames()

    def test_reference_data_and_partition(self):
        for result,n,k,sil,sizes in [(self.a,30,3,.6219086644817835,[10,11,9]),
                                      (self.b,995,4,.3245293722587854,[143,456,128,268])]:
            m=result['metadata'];t=result['tables']
            self.assertEqual((m['n'],m['K']),(n,k))
            self.assertAlmostEqual(m['silhouette'],sil,places=7)
            self.assertEqual(t['profil_cluster'].n.tolist(),sizes)
            # Reconstruct the WCSS from the returned standardized data and centers.
            wcss=np.sum((result['z']-result['centers'][result['cluster']])**2)
            expected=t['evaluasi_K'].set_index('K').loc[k,'WCSS']
            self.assertAlmostEqual(wcss,expected,places=8)

    def test_allocation_uses_training_scaler(self):
        a=allocate_profile(self.a,[8,20,6])
        b=allocate_profile(self.b,[13,np.log(92812),8])
        self.assertEqual(a['cluster'],1)
        self.assertFalse(a['di_dalam_q95'])
        self.assertLess(a['margin_relatif'],.1)
        self.assertEqual(b['cluster'],2)
        self.assertAlmostEqual(b['jarak'][1],.2789814,places=6)
        self.assertEqual(b['bootstrap_frekuensi_segmen'],{2:100})

    def test_bootstrap_and_external_validation(self):
        m=self.b['metadata']
        self.assertEqual(m['kestabilan_seed']['n'],30)
        self.assertEqual(len(self.b['tables']['bootstrap']),100)
        self.assertAlmostEqual(m['bootstrap']['mean_ARI'],.9016518,places=6)
        self.assertAlmostEqual(m['validasi_eksternal']['cramers_v'],.1352997,places=6)
        self.assertNotIn('mode',m['variabel'])

    def test_filtered_single_mode_and_invalid_samples(self):
        remote=self.people[self.people.remote_work=='Remote']
        result=run_analysis(remote)
        self.assertLess(result['metadata']['n'],995)
        self.assertIsNone(result['metadata']['validasi_eksternal'])
        self.assertEqual(result['metadata']['kestabilan_seed']['n'],0)
        with self.assertRaises(ValueError): run_analysis(self.people.head(20))
        constant=remote.copy();constant['job_sat']=8
        with self.assertRaises(ValueError): run_analysis(constant)

    def test_graphics_and_archive(self):
        pictures=report_pngs(self.a)
        self.assertEqual(len(pictures),7)
        self.assertTrue(all(data.startswith(b'\x89PNG') for _,_,data in pictures))
        with zipfile.ZipFile(io.BytesIO(result_zip(self.a,pictures))) as archive:
            self.assertIn('gambar/04_dendrogram.png',archive.namelist())
            self.assertIn('hasil/ringkasan.json',archive.namelist())
            self.assertIn('hasil/data_analisis.csv',archive.namelist())


if __name__=='__main__': unittest.main()
