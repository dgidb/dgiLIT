from contextlib import chdir
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


NOTEBOOK = (Path(__file__).resolve().parents[1] / 'notebooks/test_sets/test5_dgidb_qwen_v3_prompt'
            / '02_analysis.ipynb')


def recovery_fixture():
    import pandas as pd

    truth = pd.DataFrame([
        (100, 'Target', 'GENE'),
        (100, 'Target', 'DIFFERENT GENE'),
        (200, 'Recovered', 'GENE'),
        (300, 'Mixed', 'GENE'),
    ], columns=['pmid', 'drug_name', 'gene_name']).assign(context='Fixture context')
    attempts = pd.DataFrame([
        (100, 'Other', 'GENE', 'Other', 'valid', False),
        (100, ' target ', ' gene ', 'Target', 'failed', None),
        (200, 'Recovered', 'GENE', 'Recovered', 'valid', False),
        (200, 'Recovered', 'GENE', 'Recovered', 'valid', True),
        (200, 'Recovered', 'GENE', 'Recovered', 'failed', None),
        (300, 'Mixed', 'GENE', 'Mixed', 'valid', False),
        (300, 'Mixed', 'GENE', 'Mixed', 'failed', None),
        (300, None, None, 'Untested', 'skipped', None),
    ], columns=['pmid', 'drug', 'gene', 'candidate_drugs', 'classification_status', 'interaction'])
    return truth, attempts.assign(
        block_id=range(len(attempts)), candidate_genes=attempts['gene'],
        skipped=attempts['classification_status'].eq('skipped'),
        interaction_type=None, directionality=None, evidence=None,
        error_message=attempts['classification_status'].eq('failed').map({True: 'Invalid model response'}),
    )


@unittest.skipUnless(all(find_spec(name) for name in ('pandas', 'numpy', 'xlsxwriter', 'openpyxl')),
                     'Recovery workbook uses the optional notebook dependencies')
class RecoveryWorkbookTests(unittest.TestCase):
    def test_recovery_workbook_uses_exact_pair_attempts_across_contexts(self):
        import pandas as pd

        truth, attempts = recovery_fixture()
        cells = json.loads(NOTEBOOK.read_text())['cells']
        workbook_cell = next(cell for cell in cells if cell['id'] == '688c08c8')
        namespace = {
            'truth_df': truth,
            'all_pred_df': attempts,
            'pred_df': attempts.loc[attempts['classification_status'].eq('valid')],
            'failed_df': attempts.loc[attempts['classification_status'].eq('failed')],
        }
        with TemporaryDirectory() as temp, chdir(temp):
            exec(compile(''.join(workbook_cell['source']), str(NOTEBOOK), 'exec'), namespace)
            sheets = pd.read_excel('qwen3_14b_v3_interaction_recovery_review.xlsx', sheet_name=None)

        recovery = sheets['All Truth Interactions'].set_index(['pmid', 'drug', 'gene'])
        self.assertEqual(len(recovery), 4)
        failed = recovery.loc[(100, 'TARGET', 'GENE')]
        self.assertTrue(failed['candidate_present'])
        self.assertTrue(failed['classification_failed'])
        self.assertEqual(failed['failure_mode'], 'Classification failed')
        self.assertEqual(failed['candidate_drugs'], 'Other;Target')
        missing = recovery.loc[(100, 'TARGET', 'DIFFERENT GENE')]
        self.assertFalse(missing['candidate_present'])
        self.assertEqual(missing['failure_mode'], 'Candidate pair not generated')
        self.assertEqual(recovery.loc[(200, 'RECOVERED', 'GENE'), 'failure_mode'], 'Recovered')
        self.assertEqual(recovery.loc[(300, 'MIXED', 'GENE'), 'failure_mode'], 'Classification failed')
        summary = sheets['Summary'].set_index('metric')['value']
        self.assertEqual(summary['Candidate present'], 3)
        self.assertEqual(summary['Recovered'], 1)
