"""End-to-end checks for the published predictor. Run inside its Conda environment."""
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREDICT = os.path.join(ROOT, 'predict.py')
EXAMPLE = os.path.join(ROOT, 'examples', 'test.smi')
# name, bitter label, bitter score, sweet label, sweet score from the original models
EXPECTED = [
    ('1', 'False', 0.172895895, 'True', 0.820385373),
    ('2', 'False', 0.227750724, 'True', 0.778667638),
    ('3', 'True', 0.873415293, 'False', 0.118068002),
    ('4', 'False', 0.024477559, 'True', 0.958280401),
]


class PredictorCliTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.work)

    def run_cli(self, *args):
        proc = subprocess.Popen([sys.executable, PREDICT] + list(args),
                                cwd=self.work, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, universal_newlines=True)
        stdout, stderr = proc.communicate()
        return proc.returncode, stdout, stderr

    def test_example_from_another_directory(self):
        shutil.copyfile(EXAMPLE, os.path.join(self.work, 'input.smi'))
        output = os.path.join(self.work, 'runs', 'first')
        code, _, stderr = self.run_cli('input.smi', 'smiles', os.path.join('runs', 'first'))
        self.assertEqual(code, 0, stderr)
        with open(os.path.join(output, 'output.csv')) as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r['name'] for r in rows], [e[0] for e in EXPECTED])
        for row, (_, bitter, bitter_prob, sweet, sweet_prob) in zip(rows, EXPECTED):
            self.assertEqual(row['bitter_taste'], bitter)
            self.assertEqual(row['sweet_taste'], sweet)
            self.assertAlmostEqual(float(row['bitter_prob']), bitter_prob, places=6)
            self.assertAlmostEqual(float(row['sweet_prob']), sweet_prob, places=6)

    def test_rejects_unsupported_format(self):
        code, _, stderr = self.run_cli(EXAMPLE, 'sdf', 'results')
        self.assertEqual(code, 2, stderr)
        self.assertIn('smiles', stderr)
        self.assertNotIn('Traceback', stderr)
        self.assertFalse(os.path.exists(os.path.join(self.work, 'results')))

    def test_missing_input(self):
        code, _, stderr = self.run_cli('missing.smi', 'smiles', 'results')
        self.assertEqual(code, 2, stderr)
        self.assertIn('missing.smi', stderr)
        self.assertNotIn('Traceback', stderr)
        self.assertFalse(os.path.exists(os.path.join(self.work, 'results')))

    def test_output_path_is_a_file(self):
        path = os.path.join(self.work, 'results')
        with open(path, 'w') as f:
            f.write('keep this file')
        code, _, stderr = self.run_cli(EXAMPLE, 'smiles', path)
        self.assertEqual(code, 2, stderr)
        self.assertNotIn('Traceback', stderr)
        with open(path) as f:
            self.assertEqual(f.read(), 'keep this file')


if __name__ == '__main__':
    unittest.main()
