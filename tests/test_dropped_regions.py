"""Cleaning audit records must match filtering and survive disk round trips."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import pandas as pd

from methylseg import MethylSegPathway


def pathway(directory):
    obj = MethylSegPathway.__new__(MethylSegPathway)
    obj.out_dir = directory
    obj.segmentor = SimpleNamespace()
    obj.merge_gap_bp = 0
    obj.merge_with_intermediate = False
    obj.merge_with_intermediate_gap_bp = 0
    obj.min_region_length = 100
    obj.min_region_cpgs = 3
    obj.genome_build = 'hg38'
    obj.exclude_centromeres = obj.exclude_telomeres = False
    return obj


def regions(chrom='chr1'):
    # Low probe count only, short only, both failures, and exact boundaries.
    return pd.DataFrame([
        dict(CpG_chrm=chrom, start=start, end=end, probe_count=count,
             avg_beta=.5, state=state)
        for start, end, count, state in [
            (100, 300, 2, 'PMD'), (400, 450, 3, 'LOW'),
            (500, 550, 1, 'HIGH'), (600, 700, 3, 'INTERMEDIATE'),
        ]
    ])


class DroppedRegionsTest(unittest.TestCase):
    def test_reasons_old_states_and_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            obj = pathway(directory)
            raw = regions()
            original = raw.copy(deep=True)
            obj.get_clean_regions(raw, sample_id='sample')
            dropped = obj.dropped_regions
            self.assertEqual(dropped.old_state.tolist(), ['PMD', 'LOW', 'HIGH'])
            self.assertEqual(dropped.reason.tolist(), [
                'low coverage ambiguous', 'length failed cutoff',
                'low coverage ambiguous; length failed cutoff',
            ])
            self.assertEqual(dropped.probe_count.tolist(), [2, 3, 1])
            self.assertEqual(dropped.sample_id.tolist(), ['sample'] * 3)
            saved = pd.read_csv(Path(directory)/'summary_files/dropped_regions.tsv', sep='\t')
            pd.testing.assert_frame_equal(saved, dropped, check_dtype=False)
            bed = pd.read_csv(Path(directory)/'summary_files/dropped_regions.bed', sep='\t', header=None)
            self.assertEqual(bed.iloc[0].tolist(), ['chr1', 100, 300, 'PMD|low_coverage_ambiguous'])
            retained = pd.read_csv(Path(directory)/'summary_files/metadata_cleaned_INTERMEDIATE.tsv', sep='\t')
            self.assertEqual(retained.start.tolist(), [600])
            pd.testing.assert_frame_equal(raw, original)

    def test_chromosome_runs_summary_and_empty_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            obj = pathway(directory)
            for chrom in ['chr1', 'chr2']:
                obj.get_clean_regions(regions(chrom), chrom=chrom, sample_id='sample')
                self.assertEqual(obj.dropped_regions.CpG_chrm.unique().tolist(), [chrom])
            paths = obj._write_summary_files(None, 'sample', write_raw_summaries=False)
            summary = Path(directory)/'summary_files/dropped_regions.tsv'
            self.assertIn(str(summary), paths)
            self.assertEqual(len(pd.read_csv(summary, sep='\t')), 6)
            obj.get_clean_regions(regions().iloc[:0], chrom='chr1', sample_id='sample')
            self.assertTrue(obj.dropped_regions.empty)
            obj._write_summary_files(None, 'sample', write_raw_summaries=False)
            self.assertEqual(pd.read_csv(summary, sep='\t').CpG_chrm.unique().tolist(), ['chr2'])
            obj.get_clean_regions(regions().iloc[:0], sample_id='sample')
            self.assertTrue(pd.read_csv(summary, sep='\t').empty)
            self.assertEqual(summary.with_suffix('.bed').read_text(), '')

    def test_filters_apply_after_merging_and_keep_absorption_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            obj = pathway(directory)
            raw = pd.DataFrame([
                dict(CpG_chrm='chr1', start=start, end=end, probe_count=1,
                     avg_beta=.5, state=state)
                for start, end, state in [
                    (100, 150, 'PMD'), (150, 200, 'PMD'),
                    (200, 250, 'INTERMEDIATE'),
                ]
            ])
            obj.get_clean_regions(raw, sample_id='sample')
            self.assertEqual(obj.dropped_regions.iloc[0].n_segments, 2)
            obj.merge_with_intermediate = True
            obj.get_clean_regions(raw, sample_id='sample')
            # PMD now passes both cutoffs; the separate intermediate candidate fails.
            self.assertEqual(obj.dropped_regions.old_state.tolist(), ['INTERMEDIATE'])
            obj.get_clean_regions(raw, sample_id='sample', min_cpgs=4)
            pmd = obj.dropped_regions.loc[obj.dropped_regions.old_state == 'PMD'].iloc[0]
            self.assertTrue(pmd.contains_intermediate)
            self.assertEqual(pmd.n_intermediate_segments, 1)


if __name__ == '__main__':
    unittest.main()
