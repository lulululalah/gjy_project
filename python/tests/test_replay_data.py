from pathlib import Path
import csv
import hashlib
import io
import sys
import unittest

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dataset.csv_io import restore_training_csv,exchange_csv_bytes,csv_records


class ReplayDataTests(unittest.TestCase):
    def test_restoration_preserves_every_other_byte_including_float_strings_and_crlf(self):
        old=b'graph_id,model_name,id,area,label\r\n7,"plane, a",2,0.10000000000000001,0\r\n7,"plane, a",3,1e-12,2\r\n'
        current=old.replace(b'00000001,0',b'00000001,2')
        changes=[dict(model_name='plane, a',face_id='2',old_label='0',new_label='2')]
        self.assertEqual(restore_training_csv(current,changes,hashlib.sha256(old).hexdigest()),old)

    def test_missing_duplicate_stale_or_wrong_hash_restoration_is_rejected(self):
        data=b'graph_id,model_name,id,label\n0,p,1,2\n'
        good=dict(model_name='p',face_id=1,old_label=0,new_label=2)
        for changes,digest in [([good,good],'none'),([{**good,'face_id':2}],'none'),
                               ([{**good,'new_label':0}],'none'),([good],'wrong')]:
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):restore_training_csv(data,changes,digest)

    def test_swap_keeps_original_non_graph_bytes_and_all_face_labels(self):
        train=b'graph_id,model_name,id,area,label\r\n9,a,1,0.10000000000000001,2\r\n3,b,2,1e-12,0\r\n'
        test=b'graph_id,model_name,id,area,label\r\n0,incoming,4,123.000,2\r\n1,other,6,2e+2,1\r\n'
        a,b,out=exchange_csv_bytes(train,test,'incoming')
        before=sorted(line.partition(b',')[2] for raw in [train,test] for line in raw.splitlines(keepends=True)[1:])
        after=sorted(line.partition(b',')[2] for raw in [a,b] for line in raw.splitlines(keepends=True)[1:])
        self.assertEqual(before,after)
        fa,fb=pd.read_csv(io.BytesIO(a)),pd.read_csv(io.BytesIO(b))
        self.assertIn('incoming',set(fa.model_name));self.assertNotIn(out,set(fa.model_name))
        self.assertIn(out,set(fb.model_name));self.assertNotIn('incoming',set(fb.model_name))
        self.assertFalse(set(fa.model_name)&set(fb.model_name))
        self.assertEqual(exchange_csv_bytes(train,test,'incoming')[2],out)

    def test_incompatible_schemas_overlap_and_absent_incoming_are_rejected(self):
        a=b'graph_id,model_name,id,label\n0,a,1,2\n'
        for b,incoming in [(a,'a'),(a.replace(b',a,',b',b,'),'missing'),
                           (a.replace(b',label',b',other'),'a')]:
            with self.assertRaises(ValueError):exchange_csv_bytes(a,b,incoming)

    def test_unused_diagnostic_columns_are_aligned_without_reserializing_geometry(self):
        train=b'graph_id,model_name,id,area,label\r\n9,"a, plane",1,0.10000000000000001,2\r\n3,b,2,1e-12,0\r\n'
        test=b'graph_id,model_name,id,hasSmallFlatInnerLoop,area,label\r\n0,incoming,4,1,123.000,2\r\n1,other,6,0,2e+2,1\r\n'
        a,b,_=exchange_csv_bytes(train,test,'incoming')
        before={row['model_name']:row for data in [train,test] for row in csv.DictReader(io.StringIO(data.decode()))}
        after={row['model_name']:row for data in [a,b] for row in csv.DictReader(io.StringIO(data.decode()))}
        for name,row in before.items():
            self.assertEqual(after[name]['area'],row['area'])
            self.assertEqual(after[name]['label'],row['label'])
            self.assertEqual(after[name]['hasSmallFlatInnerLoop'],row.get('hasSmallFlatInnerLoop',''))
        self.assertIn(b'0.10000000000000001',a+b)
        self.assertIn(b'1e-12',a+b)

    def test_duplicate_face_identity_is_rejected(self):
        with self.assertRaises(ValueError):
            csv_records(b'graph_id,model_name,id,label\n0,a,1,2\n0,a,1,2\n')

    def test_explicit_exchange_preserves_original_fields_and_rejects_nontraining_choice(self):
        train=b'graph_id,model_name,id,area,label\n0,a,1,1.00000000000001,2\n1,b,2,2e-12,0\n'
        test=b'graph_id,model_name,id,area,label\n0,incoming,3,3.00,2\n'
        a,b,out=exchange_csv_bytes(train,test,'incoming',outgoing='b')
        self.assertEqual(out,'b')
        self.assertIn(b'b,2,2e-12,0',b)
        self.assertIn(b'a,1,1.00000000000001,2',a)
        self.assertIn(b'incoming,3,3.00,2',a)
        for invalid in ['missing','incoming']:
            with self.assertRaisesRegex(ValueError,'original training'):
                exchange_csv_bytes(train,test,'incoming',outgoing=invalid)


if __name__=='__main__':unittest.main()
