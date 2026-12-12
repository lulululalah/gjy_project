import sys,unittest
from pathlib import Path
from copy import deepcopy
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dataset.splits import stratified_split,merge_validation_into_training


class RepartitionTests(unittest.TestCase):
    def test_validation_merge_preserves_test_members_and_other_model_fields(self):
        before=stratified_split(self.models());saved=deepcopy(before)
        after=merge_validation_into_training(before)
        self.assertEqual(before,saved)
        self.assertEqual(Counter(r['split'] for r in after),Counter(train=75,test=25))
        self.assertEqual([r for r in after if r['split']=='test'],[r for r in before if r['split']=='test'])
        for old,new in zip(before,after):
            self.assertEqual({k:v for k,v in old.items() if k!='split'},{k:v for k,v in new.items() if k!='split'})
        self.assertEqual(Counter(r['split'] for r in after if r['origin']=='legacy25'),Counter(train=18,test=6))
        self.assertEqual(merge_validation_into_training(after),after)

    def test_validation_merge_rejects_leakage_and_invalid_counts(self):
        rows=stratified_split(self.models())
        train=next(r for r in rows if r['split']=='train');test=next(r for r in rows if r['split']=='test')
        test['source_sha256']=train['source_sha256']
        with self.assertRaisesRegex(ValueError,'leakage'):merge_validation_into_training(rows)
        with self.assertRaisesRegex(ValueError,'100 unique'):merge_validation_into_training(rows[:-1])
        with self.assertRaisesRegex(ValueError,'75 training'):merge_validation_into_training(self.models())

    def models(self):
        rows=[dict(dataset_id=f'{i:03d}',origin='legacy25' if i>75 and i!=78 else 'replacement' if i==78 else 'added75',
                   name=f'Aircraft {i}',source_sha256=f'src{i}',step_sha256=f'step{i}',geometry_fingerprint=f'geo{i}',
                   group_id=f'airframe_{i:03d}',split='test') for i in range(1,101)]
        for i in [7,8,11,88,89]:rows[i]['name']='Boeing 737 variant '+str(i)
        for i in [9,10,84]:rows[i]['name']='Boeing 777 variant '+str(i)
        rows[32]['name']='F-16';rows[33]['name']='F16C'
        return rows

    def test_requested_source_balance_and_family_integrity(self):
        rows=self.models();before=deepcopy(rows);out=stratified_split(rows)
        self.assertEqual(rows,before)
        self.assertEqual(Counter(r['split'] for r in out),Counter(train=60,validation=15,test=25))
        self.assertEqual(Counter(r['split'] for r in out if r['origin']=='legacy25'),Counter(train=14,validation=4,test=6))
        for ids in [[7,8,11,88,89],[9,10,84],[32,33]]:
            self.assertEqual(len({out[i]['split'] for i in ids}),1)
        self.assertEqual(out,stratified_split(rows))
        self.assertNotEqual(out,stratified_split(rows,124))

    def test_geometry_and_source_groups_are_preserved(self):
        rows=self.models();rows[0]['source_sha256']=rows[99]['source_sha256']
        rows[1]['geometry_fingerprint']=rows[98]['geometry_fingerprint']
        out=stratified_split(rows)
        self.assertEqual(out[0]['split'],out[99]['split'])
        self.assertEqual(out[1]['split'],out[98]['split'])

    def test_invalid_counts_and_impossible_groups_fail_without_mutating_input(self):
        with self.assertRaisesRegex(ValueError,'100 unique'):stratified_split(self.models()[:-1])
        rows=self.models();rows[77]['origin']='legacy25'
        with self.assertRaisesRegex(ValueError,'24 retained'):stratified_split(rows)
        rows=self.models()
        for r in rows:r['group_id']='all_related'
        before=deepcopy(rows)
        with self.assertRaisesRegex(ValueError,'Cannot fit'):stratified_split(rows)
        self.assertEqual(rows,before)


if __name__=='__main__':unittest.main()
