"""Compare the complete pathway with independently assembled components.

Real example inputs are restricted to a small chr1 interval for CI runtime.
This is an integration check, not a whole-genome or accuracy benchmark.
"""
import gzip
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from methylseg import (
    CTMethylSegHMM,
    MethylDataPrep,
    MethylSegmentor,
    MethylSegPathway,
    MethylStateAnalyzer,
    MethylStateAssigner,
    MethylStateAssignmentMethod,
    StickyCategoricalMethylSegHMM,
)
from methylseg import data_manager
from methylseg.helper_classes import DATA_DIR


SAMPLES = {
    "450k": ("TCGA-BD-A3EP-01A_450k.tsv.gz", [(40_000, "40kb"), (450_000, "450kb")]),
    "wgbs": ("WGBS_colon-primary-tumor_1_wgbs.tsv.gz", [(500, "500bp"), (40_000, "40kb"), (450_000, "450kb")]),
}


@pytest.fixture(scope="session")
def reference_dir(tmp_path_factory):
    configured = os.environ.get("METHYLSEG_TEST_DATA_DIR")
    reference = Path(configured) if configured else DATA_DIR / "reference_files"
    if all((reference / filename).is_file() for filename, _ in SAMPLES.values()):
        return reference
    # The downloader skips nonempty directories and can remove their contents.
    # Give it an isolated empty directory rather than touching a user's data.
    isolated = tmp_path_factory.mktemp("methylseg-download")
    original = data_manager.DATA_DIR
    try:
        data_manager.DATA_DIR = isolated
        data_manager.download_data_files()
    finally:
        data_manager.DATA_DIR = original
    reference = isolated / "reference_files"
    missing = [name for name, _ in SAMPLES.values() if not (reference / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Downloaded archive lacks example samples: {missing}")
    return reference


def example_slice(source, dest, resolution):
    # Select a contiguous genomic region, keeping the original file format.
    # The WGBS input is dense; a smaller interval bounds HMM and CI memory use.
    end = 10_000_000 if resolution == "450k" else 1_000_000
    with gzip.open(source, "rt") as src, open(dest, "w") as out:
        for line in src:
            fields = line.rstrip().split("\t")
            if fields[0] == "CpG_chrm":
                out.write(line)
                continue
            if fields[0] == "chr1" and 0 <= float(fields[1]) < end:
                out.write(line)
    sample, _ = MethylDataPrep(
        meth_file=dest, sample_id="example", resolution=resolution,
        min_coverage=3, retain_removed_rows=False,
    ).prepare()
    assert len(sample.meth_data) >= 100, "Example slice has insufficient CpGs"
    return sample


@pytest.mark.parametrize("resolution", ["450k", "wgbs"])
def test_pathway_matches_independent_components(resolution, reference_dir, tmp_path):
    filename, expected_windows = SAMPLES[resolution]
    sample = example_slice(reference_dir / filename, tmp_path / "sample.tsv", resolution)
    # A bounded CT fit makes the integration test suitable for CI while still
    # executing the real backend. Both paths receive the same configuration.
    hmm_params = ({"n_emissions": 4, "holding_time_guess": 1_500_000,
                   "algorithm": "forward-backward", "max_iter": 2, "tol": 1e-2}
                  if resolution == "450k" else
                  {"stay_prob": 0.99995, "emission_mismatch_prob": 0.45,
                   "fit_transitions": False})
    pathway = MethylSegPathway(
        train_sample_info=sample, train_chroms=["chr1"], max_cpg_per_chrom=2000,
        hmm_params=hmm_params, out_dir=tmp_path / "pathway", random_state=42,
    )
    pathway.run_pathway(chroms=["chr1"], min_probes=3, verbose=False)

    with pytest.warns(UserWarning, match="Window specs and resolution"):
        assigner = MethylStateAssigner(random_state=42, out_dir=tmp_path / "parts")
    assigner.train_kmeans_for_sample(sample, train_chroms=["chr1"], max_cpg_per_chrom=2000)
    analyzer = MethylStateAnalyzer(assigner, out_dir=tmp_path / "parts")
    hmm = (CTMethylSegHMM(n_states=4, **hmm_params) if resolution == "450k" else
           StickyCategoricalMethylSegHMM(n_states=4, random_state=42, **hmm_params))
    segmentor = MethylSegmentor(analyzer, hmm, MethylStateAssignmentMethod.KMEANS,
                                out_dir=tmp_path / "parts", random_state=42)
    # Sticky run_on_all_chroms segments the selected sample jointly; CT uses chr1.
    segmented, _ = segmentor.segment_sample(sample, chrom=None if resolution == "wgbs" else "chr1")
    regions = segmentor.create_regions(state_col="hmm_state_readable", region_min_probes=3)
    if resolution == "450k":
        regions = regions.copy()
        regions["length"] = regions["end"] - regions["start"]
        regions = regions.loc[regions["length"] > pathway.min_region_length].copy()

    assert not regions.empty, "Expected at least one segmented region"
    assert pathway.assigner.window_specs == assigner.window_specs == expected_windows
    assert_frame_equal(pathway.assigner.train_emission_df, assigner.train_emission_df)
    np.testing.assert_array_equal(pathway.assigner.train_labels, assigner.train_labels)
    assert_frame_equal(pathway.segmentor.meth_data.reset_index(drop=True), segmented.reset_index(drop=True))
    assert_frame_equal(pathway.segmentor.regions_df.reset_index(drop=True), regions.reset_index(drop=True))

    # Use the public cleaner with the independently generated raw regions and
    # compare all per-state cleaned records with the end-to-end output.
    cleaner = MethylSegPathway(train_sample_info=sample, hmm_params=hmm_params,
                              out_dir=tmp_path / "parts", random_state=42)
    cleaner.get_clean_regions(regions_df=regions, sample_id=sample.sample_id,
                              chrom=None, generate_summary_files=True)
    for state in ("LOW", "INTERMEDIATE", "HIGH", "PMD"):
        path = f"summary_files/metadata_cleaned_{state}.tsv"
        assert_frame_equal(pd.read_csv(tmp_path / "pathway" / path, sep="\t"),
                           pd.read_csv(tmp_path / "parts" / path, sep="\t"))


@pytest.mark.parametrize("resolution", ["450k", "wgbs"])
def test_deferred_windows_resolve_during_preparation(resolution):
    from methylseg import SampleInfo

    sample = SampleInfo("tiny", pd.DataFrame({
        "CpG_chrm": ["chr1", "chr1"], "CpG_beg": [100, 200],
        "CpG_end": [102, 202], "beta": [0.2, 0.8],
    }), resolution=resolution)
    with pytest.warns(UserWarning, match="Window specs and resolution"):
        assigner = MethylStateAssigner()
    _, emissions = assigner.prepare_sample_for_clustering(sample)
    assert assigner.window_specs == SAMPLES[resolution][1]
    assert all(f"{label}_avg_meth" in emissions for _, label in assigner.window_specs)


def test_missing_windows_have_explicit_errors():
    with pytest.warns(UserWarning, match="Window specs and resolution"):
        assigner = MethylStateAssigner()
    with pytest.raises(ValueError, match="Window specs"):
        assigner.fit_kmeans_on_emissions(pd.DataFrame())
    with pytest.raises(ValueError, match="Window specs"):
        MethylStateAnalyzer(assigner).set_state_cutoffs()


def test_analyzer_created_before_window_resolution():
    with pytest.warns(UserWarning, match="Window specs and resolution"):
        assigner = MethylStateAssigner()
    analyzer = MethylStateAnalyzer(assigner)
    assigner._ensure_window_specs("wgbs")
    analyzer.set_state_cutoffs()
    analyzer.pretty_print_rules()
