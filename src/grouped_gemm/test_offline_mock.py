"""CPU checks for sm_89/sm_90 MoE workloads, tail waste and timing boundaries.
Int32 [Q,4] tasks require 16 B alignment. Small CPU matrices stand in for
fp16 [4*T,1408] outputs and fp32 references to test numerical edge cases.
# vs moe_permute / gemm_pipelined: check packed offsets before timing projection.
"""
import csv
import io
import json
import unittest
from contextlib import nullcontext
from unittest.mock import patch

if __package__:
    from . import workload_gen as w
else:
    import workload_gen as w


class OfflineTests(unittest.TestCase):
    def test_matrix(self):
        for seed in (42, 123, 456, 789):
            for tokens in (32, 512, 4096):
                for dist in ('balanced', 'hotspot', 'concentrated'):
                    routes = w.generate_routes(tokens, dist, seed)
                    self.assertEqual(routes, w.generate_routes(tokens, dist, seed))
                    self.assertEqual(len(routes), tokens)
                    self.assertTrue(all(len(row) == len(set(row)) == 4 for row in routes))
                    counts = w.generate_counts(tokens, dist, seed)
                    self.assertEqual(sum(counts), 4 * tokens)
                    stats = w.cell_stats(tokens, dist, seed)
                    if dist == 'concentrated':
                        self.assertEqual(stats['active_experts'], 5)
                    elif dist == 'hotspot':
                        self.assertAlmostEqual(sum(counts[:6]) / (4*tokens), .6, delta=.09)
                    elif tokens == 4096:
                        self.assertLess(max(counts), 350)
                    tasks = w.build_task_table(counts)
                    self.assertEqual(len(tasks), stats['Q'])
                    self.assertEqual(stats['U'], (4*tokens + 63)//64 + 59)
                    self.assertLessEqual(len(tasks), stats['U'])
                    # M pid -> expert and packed row interval. Check every tail.
                    cursor = 0
                    remaining = counts.copy()
                    for expert, start, valid, reserved in tasks:
                        self.assertEqual((start, valid, reserved),
                                         (cursor, min(64, remaining[expert]), 0))
                        self.assertGreater(valid, 0)
                        remaining[expert] -= valid
                        cursor += valid
                    self.assertEqual(remaining, [0]*60)
                    self.assertEqual(cursor, 4*tokens)

    def test_manifest(self):
        with patch.object(w.Path, 'write_text') as write:
            w.export_manifest('manifest.json')
            w.export_manifest('manifest.json')
        self.assertEqual(write.call_args_list[0], write.call_args_list[1])
        cells = json.loads(write.call_args.args[0])['cells']
        self.assertEqual(len({(c['seed'], c['tokens'], c['dist']) for c in cells}), 36)
        for cell in cells:
            self.assertAlmostEqual(cell['padding_waste_ratio'], 1-cell['tokens']*4/(64*cell['Q']))

    def test_full_check(self):
        ref = [[1000., 0.], [1., 0.]]
        self.assertEqual(w.verify_full([[1002.]], [[1000.]])[2], 0)
        self.assertEqual(w.verify_full([[1001., 0.], [1., .005]], ref)[2], 0)
        self.assertEqual(w.verify_full([[1003., 0.], [1., 0.]], ref)[2], 20)
        for value in (.006, float('nan'), float('inf')):
            self.assertEqual(w.verify_full([[1000., 0.], [1., value]], ref)[2], 20)
        self.assertEqual(w.verify_full([[0]], [[0]])[2], 0)
        self.assertEqual(w.verify_full([[1]], [[0]])[2], 20)
        self.assertEqual(w.verify_full(ref + [[0., 0.]], ref)[2], 21)
        self.assertEqual(w.verify_full([[1], [2]], ref)[2], 21)
        self.assertEqual(w.verify_full(ref, ref, [([7, 8], [7, 7])])[2], 21)
        with self.assertRaises(ValueError):
            w.build_task_table([-1] + [0]*59)

    def test_timing(self):
        calls = []
        counts = w.generate_counts(32, 'hotspot', 123)

        def build(data):
            calls.append('build')
            return w.build_task_table(data)

        class Timer:
            context = nullcontext()
            b_calls = 0

            def measure(self, regime, operation):
                before = len(calls)
                result = operation()
                expected = {'A': ['project'], 'B': ['build', 'project'], 'C': ['pipeline']}
                self_test.assertEqual(calls[before:], expected[regime])
                if regime == 'B':
                    self.b_calls += 1
                    if self.b_calls == 6:
                        return 2., result
                return 1., result

        self_test = self
        pipeline = lambda: calls.append('pipeline')
        records, summary = w.benchmark_interleaved_abc(
            tokens=32, dist='hotspot', seed=123, run_id='mock', gpu_name='cpu',
            sm_arch='mock', git_commit='mock', counts=counts, build_table=build,
            projections={'cuda': lambda table: calls.append('project')},
            e2e={'cuda': pipeline, 'torch.mm': pipeline, 'torch.bmm': pipeline},
            validate=lambda *args: (0., 0., 0), timer=Timer())
        self.assertEqual(calls.count('build'), 7)
        self.assertEqual(len(records), 25)
        self.assertEqual(summary['B', 'cuda']['exit_code'], 30)
        self.assertEqual(summary['B', 'cuda']['median_ms'], 1.)
        self.assertEqual(summary['A', 'cuda']['cv_pct'], 0.)
        for row in records:
            self.assertEqual(row['pass_gate'], row['regime'] != 'B')
            self.assertAlmostEqual(row['tflops_effective'],
                                   2*128*2048*1408/(row['latency_ms']*1e9))
        output = io.StringIO()
        w.write_csv(output, records)
        header, *data = csv.reader(io.StringIO(output.getvalue()))
        self.assertEqual(header, ('run_id gpu_name sm_arch git_commit seed round tokens dist '
                                  'regime impl total_rows active_experts total_m_tiles_Q '
                                  'static_upper_U latency_ms tflops_effective rel_l2 '
                                  'max_row_l2 pass_gate').split())
        self.assertTrue(all(len(row) == 19 for row in data))


if __name__ == '__main__':
    unittest.main()
