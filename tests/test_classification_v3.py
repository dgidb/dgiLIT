from __future__ import annotations

from contextlib import closing, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pydantic import create_model
from pydantic.json_schema import GenerateJsonSchema

from dgilit import InteractionClassificationPrompt, classification_result_model, prepare_classification, validate_classification
from dgilit.evaluation import load_v2_baseline, main as evaluate, reviewed_cases, run_comparison, summarize
from dgilit.pmc_cli import main as pmc_command
from dgilit.pmc_pipeline import CheckpointConfigurationError, PMCPipeline, PipelineConfig
from dgilit.references import REF_DIR, assemble_system_prompt, load_vocabulary


class ClassificationTests(unittest.TestCase):
    def setUp(self):
        self.positive = dict(drug='Drug', gene='GENE', interaction=True,
                             interaction_type='inhibitor', directionality='inhibiting',
                             evidence='Drug inhibits GENE.', error_message=None)
        self.payload = dict(version='v3', context='Results: Drug inhibits GENE.',
                            candidate_drug='Drug', candidate_gene='GENE')

    def test_contract_and_legacy(self):
        self.assertTrue(validate_classification(self.positive, **self.payload).interaction)
        for change in [dict(drug='Other'), dict(gene='OTHER'), dict(interaction='true'),
                       dict(interaction_type='inhibition'), dict(directionality='activating'),
                       dict(evidence='Drug binds GENE.'), dict(evidence=None),
                       dict(interaction=False), dict(error_message='generation failed'),
                       dict(interaction_type=None), dict(directionality=None)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_classification(self.positive | change, **self.payload)
        negative = self.positive | dict(interaction=False, evidence=None,
                                      interaction_type=None, directionality=None)
        self.assertFalse(validate_classification(negative, **self.payload).interaction)
        unknown = self.positive | dict(interaction_type='other/unknown', directionality='unclear')
        self.assertTrue(validate_classification(unknown, **self.payload).interaction)
        response = unknown | dict(evidence='GENE overexpression conferred resistance to Drug.')
        self.assertTrue(validate_classification(response, **(self.payload | dict(context=response['evidence']))).interaction)
        # Existing v2 free-text labels remain accepted.
        self.assertEqual(classification_result_model('v2').model_validate(
            self.positive | dict(interaction_type='inhibition')).interaction_type, 'inhibition')
        labels = classification_result_model('v3').model_json_schema()['properties']['interaction_type']['anyOf'][0]['enum']
        self.assertEqual(set(labels), set(load_vocabulary()))

    def test_references_and_deterministic_assembly(self):
        prompt = InteractionClassificationPrompt('v3')
        original = prompt.build_system_prompt()
        self.assertEqual(original, prompt.build_system_prompt())
        self.assertEqual(len(load_vocabulary()), 30)
        self.assertEqual(load_vocabulary()['antibody']['source_rows'], [10, 19])
        for name in ('data_model.md', 'druggable_genome.md', 'interaction_types.md'):
            self.assertIn((REF_DIR / name).read_text().strip(), original)
        with tempfile.TemporaryDirectory() as temp:
            refs = Path(temp) / 'ref'
            shutil.copytree(REF_DIR, refs)
            with (refs / 'data_model.md').open('a') as f:
                f.write('\nAdditional definition.')
            self.assertNotEqual(original, assemble_system_prompt('v3', prompt.PROMPT_DIR, refs))
            (refs / 'interaction_types.md').unlink()
            with self.assertRaises(FileNotFoundError):
                assemble_system_prompt('v3', prompt.PROMPT_DIR, refs)
            self.assertEqual(assemble_system_prompt('v2', prompt.PROMPT_DIR, refs),
                             (prompt.PROMPT_DIR / 'v2.text').read_text())
            vocabulary = json.loads((refs / 'interaction_vocabulary.json').read_text())
            vocabulary['types'].append(vocabulary['types'][0])
            (refs / 'interaction_vocabulary.json').write_text(json.dumps(vocabulary))
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                load_vocabulary(refs)

    def test_prepared_v3_reuses_reference_model_and_schema(self):
        expected_prompt = InteractionClassificationPrompt('v3').build_system_prompt()
        expected_model = classification_result_model('v3')
        expected_schema = json.dumps(expected_model.model_json_schema())
        inputs = {key: value for key, value in self.payload.items() if key != 'version'}

        with (
            patch('dgilit.dgilit_models.load_vocabulary', wraps=load_vocabulary) as load,
            patch('dgilit.references.load_vocabulary', wraps=load_vocabulary) as reload,
            patch('dgilit.dgilit_models.assemble_system_prompt', wraps=assemble_system_prompt) as assemble,
            patch('dgilit.dgilit_models.create_model', wraps=create_model) as create,
            patch.object(GenerateJsonSchema, 'generate', autospec=True,
                         side_effect=GenerateJsonSchema.generate) as generate,
        ):
            prepared = prepare_classification('v3')
            for _ in range(2):
                self.assertEqual(prepared.prompt.build_system_prompt(), expected_prompt)
                schema = prepared.result_model.model_json_schema()
                self.assertEqual(json.dumps(schema), expected_schema)
                schema['properties'].clear()
                parsed = prepared.result_model.model_validate(self.positive)
                self.assertEqual(prepared.validate(parsed, **inputs).model_dump(), self.positive)
            with self.assertRaisesRegex(ValueError, 'Interaction type and directionality disagree'):
                prepared.validate(self.positive | {'directionality': 'activating'}, **inputs)
            self.assertEqual(json.dumps(prepared.schema), expected_schema)
            for operation in (load, assemble, create, generate):
                self.assertEqual(operation.call_count, 1)
            reload.assert_not_called()
        self.assertEqual(prepared.result_model.model_json_schema(by_alias=False, mode='serialization'),
                         expected_model.model_json_schema(by_alias=False, mode='serialization'))

    def test_reference_change_invalidates_execution_fingerprint(self):
        from test_pmc_pipeline import FakeClient, FakeTagger, FakeLLM
        with tempfile.TemporaryDirectory() as temp:
            refs = Path(temp) / 'ref'
            shutil.copytree(REF_DIR, refs)
            output = Path(temp) / 'run'
            backends = dict(client=FakeClient({}), pretagger=FakeTagger(), llm=FakeLLM())
            with (patch.object(InteractionClassificationPrompt, 'REF_DIR', refs),
                  patch('dgilit.pmc_pipeline._model_revision', return_value='test')):
                p = PMCPipeline(output, PipelineConfig(prompt_version='v3'), **backends)
                with closing(p.store.db):
                    p._ensure_models()
                    system = p.prompt.build_system_prompt()
                    with (refs / 'data_model.md').open('a') as f:
                        f.write('\nChanged reference.')
                    self.assertEqual(p.prompt.build_system_prompt(), system)
                reopened = PMCPipeline(output, **backends)
                with closing(reopened.store.db):
                    with self.assertRaisesRegex(ValueError, 'new output directory'):
                        reopened._ensure_models()
                    self.assertNotEqual(reopened.prompt.build_system_prompt(), system)

    def test_pipeline_rejects_malformed_and_accepts_valid_v3(self):
        from test_pmc_pipeline import FakeClient, FakeTagger, article
        class LLM:
            last_generation_stats = {}
            context_windows = staticmethod(lambda *a, **kw: [(0, len(a[1]))])
            def invoke_json(inner, *args):
                return SimpleNamespace(parsed_json=self.positive | {'drug': 'wrong'})
        with tempfile.TemporaryDirectory() as temp:
            p = PMCPipeline(temp, PipelineConfig(start='2020-01-01', end='2020-12-31', prompt_version='v3'),
                            client=FakeClient({'PMC1': article()}), pretagger=FakeTagger(), llm=LLM(),
                            min_free_bytes=0, cache_bytes=100000)
            with patch('dgilit.pmc_pipeline._model_revision', return_value='test'):
                p.run(pilot_only=True)
            task = p.store.db.execute('SELECT * FROM tasks').fetchone()
            self.assertEqual(task['status'], 'failed')
            p.llm.invoke_json = lambda *a: SimpleNamespace(parsed_json=self.positive)
            p._classify(task, article())
            task = p.store.db.execute('SELECT * FROM tasks').fetchone()
            self.assertEqual(task['status'], 'done')
            self.assertTrue(json.loads(task['result'])['evidence_in_context'])
            p.store.db.close()

    def test_cli_selects_v3_and_keeps_saved_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            command = ['status', '--output', temp, '--prompt-version', 'v3']
            self.assertEqual(pmc_command(command + ['--start', '2020-01-01', '--end', '2020-12-31']), 0)
            self.assertEqual(pmc_command(command), 0)
            p = PMCPipeline(temp)
            with closing(p.store.db):
                self.assertEqual(p.config.prompt_version, 'v3')
                self.assertEqual(p.config.start, '2020-01-01')
            with self.assertRaises(ValueError):
                pmc_command(['status', '--output', temp, '--prompt-version', 'v2'])

    def test_checkpoint_access_without_v3_references(self):
        from test_pmc_pipeline import FakeClient, FakeTagger, FakeLLM, article
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'run'
            llm = FakeLLM()
            p = PMCPipeline(output, PipelineConfig(start='2020-01-01', end='2020-12-31', prompt_version='v3'),
                            client=FakeClient({'PMC1': article()}), pretagger=FakeTagger(), llm=llm,
                            min_free_bytes=0, cache_bytes=100000)
            with (closing(p.store.db), patch('dgilit.pmc_pipeline._model_revision', return_value='test'),
                  patch.object(llm, 'invoke_json', return_value=SimpleNamespace(parsed_json=self.positive))):
                self.assertEqual(p.run()['tasks'], {'done': 1})

            with (patch.object(InteractionClassificationPrompt, 'REF_DIR', Path(temp) / 'missing'),
                  patch('dgilit.qwen.Qwen3JsonClient') as qwen,
                  patch('dgilit.tagging.BioBertEntityTagger') as tagger,
                  patch('dgilit.pmc_store.Store.check_space')):
                args = ['--output', str(output)]
                with redirect_stdout(StringIO()) as status:
                    self.assertEqual(pmc_command(['status', *args]), 0)
                self.assertEqual(json.loads(status.getvalue())['tasks'], {'done': 1})
                with redirect_stdout(StringIO()) as export:
                    self.assertEqual(pmc_command(['export', *args]), 0)
                self.assertEqual(json.loads(export.getvalue())['datasets']['classifications']['rows'], 1)
                with self.assertRaisesRegex(FileNotFoundError, 'interaction_vocabulary.json'):
                    pmc_command(['run', *args])
                qwen.assert_not_called()
                tagger.assert_not_called()

    def test_cli_reports_missing_checkpoint_configuration(self):
        for create_meta in (False, True):
            with self.subTest(create_meta=create_meta), tempfile.TemporaryDirectory() as temp:
                database = Path(temp) / 'state.sqlite'
                with closing(sqlite3.connect(database)) as db:
                    if create_meta:
                        db.execute('CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
                original = database.read_bytes()
                with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit) as error:
                    pmc_command(['status', '--output', temp, '--prompt-version', 'v3'])
                self.assertEqual(error.exception.code, 2)
                self.assertIn(f'Checkpoint {database} is missing its saved run configuration', stderr.getvalue())
                self.assertNotIn('Traceback', stderr.getvalue())
                with self.assertRaises(CheckpointConfigurationError):
                    PMCPipeline(temp, PipelineConfig(prompt_version='v3'))
                self.assertEqual(database.read_bytes(), original)

    def test_v3_reference_overhead_is_included_in_context_budget(self):
        from dgilit.qwen import Qwen3JsonClient
        from test_pmc_pipeline import CharacterTokenizer
        client = object.__new__(Qwen3JsonClient)
        client._context_window, client.max_tokens = 25000, 1000
        client._tokenizer = CharacterTokenizer()
        client.prompt_tokens = lambda system, user, schema: len(system) + len(user) + len(json.dumps(schema))
        prompt = InteractionClassificationPrompt('v3')
        schema = classification_result_model('v3').model_json_schema()
        text = 'Long article context. ' * 1500
        with patch.object(prompt, 'build_system_prompt', wraps=prompt.build_system_prompt) as render:
            windows = client.context_windows(prompt, text, 'Drug', 'GENE', schema)
            render.assert_called_once_with()
        self.assertGreater(len(windows), 1)
        self.assertEqual(windows[0][0], 0)
        self.assertEqual(windows[-1][1], len(text))
        for start, end in windows:
            payload = prompt.build_payload(text[start:end], 'Drug', 'GENE')
            self.assertLessEqual(client.prompt_tokens(prompt.build_system_prompt(), prompt.build_user_prompt(payload), schema)
                                 + client.max_tokens, client._context_window)

    def test_paired_evaluation_does_not_label_pending_cases(self):
        rows = [dict(id='positive', drug='Drug', gene='GENE', context='Drug inhibits GENE.',
                     review_status='reviewed', reviewer='curator', expected_interaction=True,
                     expected_interaction_type='inhibitor', expected_directionality='inhibiting'),
                dict(id='negative', drug='Drug', gene='GENE', context='Drug and GENE were mentioned.',
                     review_status='reviewed', reviewer='curator', expected_interaction=False,
                     category='co-mention'), dict(id='pending', review_status='pending')]
        outputs = iter([self.positive, self.positive | {'evidence': 'Drug and GENE were mentioned.'},
                        self.positive, self.positive | dict(interaction=False, evidence=None,
                                                          interaction_type=None, directionality=None)])
        class Client:
            last_generation_stats = {'prompt_tokens': 100, 'generation_tokens': 20}
            def invoke_json(self, *args):
                return SimpleNamespace(parsed_json=next(outputs))
        records = run_comparison(rows, Client())
        self.assertEqual(len(records), 4)
        report = summarize(rows, records)
        self.assertEqual(report['v2']['precision'], .5)
        self.assertEqual(report['v3']['precision'], 1)
        self.assertEqual(report['v3']['interaction_type_accuracy'], 1)
        self.assertTrue(report['quantitative_gate_passed'])
        self.assertEqual(report['newly_missed_positive_ids'], [])
        records[-2]['valid'] = False
        report = summarize(rows, records)
        self.assertEqual(report['v3']['recall'], 0)
        self.assertEqual(report['v3']['interaction_type_accuracy'], 0)
        self.assertEqual(report['newly_missed_positive_ids'], ['positive'])
        self.assertFalse(report['quantitative_gate_passed'])
        with self.assertRaises(ValueError):
            reviewed_cases([dict(id='unlabeled', review_status='reviewed')])

    def test_baseline_reuse_requires_same_model_context_prompt_and_settings(self):
        from dgilit.pmc_store import digest
        case = dict(id='case', drug='Drug', gene='GENE', context='Drug inhibits GENE.',
                    review_status='reviewed', reviewer='curator', expected_interaction=True)
        metadata = dict(model_id='model', model_revision='revision', max_tokens=1000,
                        temperature=0, enable_thinking=False, benchmark_sha256='benchmark', packages={'mlx': 'version'})
        record = dict(id='case', version='v2', case_hash=digest(case),
                      prompt_hash=digest(InteractionClassificationPrompt('v2').build_system_prompt()),
                      valid=True, result=self.positive)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'metadata.json').write_text(json.dumps(metadata))
            (root / 'results.jsonl').write_text(json.dumps(record) + '\n')
            self.assertEqual(load_v2_baseline(root, [case], metadata), [record])
            for key, value in [('model_revision', 'changed'), ('max_tokens', 500),
                               ('packages', {}), ('benchmark_sha256', 'changed')]:
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    load_v2_baseline(root, [case], metadata | {key: value})
            with self.assertRaisesRegex(ValueError, 'context, labels or prompt'):
                load_v2_baseline(root, [case | dict(context='different context')], metadata)
            with self.assertRaisesRegex(ValueError, 'case IDs'):
                load_v2_baseline(root, [case | dict(id='other')], metadata)
            record['prompt_hash'] = 'changed'
            (root / 'results.jsonl').write_text(json.dumps(record) + '\n')
            with self.assertRaisesRegex(ValueError, 'context, labels or prompt'):
                load_v2_baseline(root, [case], metadata)

    def test_evaluation_can_retry_same_output_after_model_startup_failure(self):
        case = dict(id='case', drug='Drug', gene='GENE', context='Drug inhibits GENE.',
                    review_status='reviewed', reviewer='curator', expected_interaction=True)
        client = SimpleNamespace(invoke_json=lambda *args: SimpleNamespace(parsed_json=self.positive))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            benchmark = root / 'benchmark.jsonl'
            benchmark.write_text(json.dumps(case) + '\n')
            output = root / 'comparisons' / 'run'
            args = [str(benchmark), '--output', str(output)]
            with (patch('dgilit.pmc_pipeline._model_revision', return_value='test'),
                  patch('importlib.metadata.version', return_value='test'),
                  patch('dgilit.qwen.Qwen3JsonClient', side_effect=[RuntimeError('model startup failed'), client]) as qwen):
                with self.assertRaisesRegex(RuntimeError, 'model startup failed'):
                    evaluate(args)
                self.assertEqual(list(output.parent.iterdir()), [])
                evaluate(args)
                artifacts = {p.name: p.read_bytes() for p in output.iterdir()}
                self.assertEqual(set(artifacts), {'metadata.json', 'system_prompts.json', 'results.jsonl', 'report.json'})
                self.assertEqual(json.loads(artifacts['report.json'])['v3']['counts']['tp'], 1)
                with self.assertRaises(FileExistsError):
                    evaluate(args)
                self.assertEqual(qwen.call_count, 2)
                self.assertEqual({p.name: p.read_bytes() for p in output.iterdir()}, artifacts)
                self.assertEqual(list(output.parent.iterdir()), [output])


if __name__ == '__main__':
    unittest.main()
