"""Tests for the frozen reference configuration (PRD §3.2).

These are the most boring tests in the repo and that is the point: the PRD's
named risk for Phase 0 is "config-fiddling as a way to avoid shipping." A test
that fails the moment someone edits d_model turns the freeze from a promise in
a document into something the test suite enforces.
"""

import dataclasses

import pytest

from config import REFERENCE_CONFIG, ModelConfig, count_parameters


# --- The freeze itself -----------------------------------------------------

# Transcribed from the PRD §3.2 table. Written out literally rather than
# derived, so that a typo in config.py cannot be "confirmed" by the same typo
# in a formula here.
FROZEN_VALUES = {
    "vocab_size": 16000,
    "d_model": 768,
    "n_layers": 12,
    "n_heads": 12,
    "n_kv_heads": 4,
    "head_dim": 64,
    "d_ff": 2048,
    "max_seq": 1024,
}


@pytest.mark.parametrize("field,expected", sorted(FROZEN_VALUES.items()))
def test_reference_config_matches_prd_section_3_2(field, expected):
    assert getattr(REFERENCE_CONFIG, field) == expected, (
        f"{field} drifted from the frozen PRD §3.2 value. Changing it is a "
        f"PRD-level decision, not an implementation detail."
    )


def test_reference_config_is_immutable():
    """Frozen in the dataclass sense, not just by convention."""
    with pytest.raises(dataclasses.FrozenInstanceError):
        REFERENCE_CONFIG.d_model = 1024


def test_no_stray_fields():
    """Every field is accounted for above, so new ones can't slip in untested."""
    declared = {f.name for f in dataclasses.fields(ModelConfig)}
    assert declared == set(FROZEN_VALUES), (
        "ModelConfig gained or lost a field; update FROZEN_VALUES deliberately."
    )


# --- Internal consistency --------------------------------------------------


def test_head_dim_tiles_d_model():
    """12 query heads x 64 dims must exactly reconstruct the 768-dim residual."""
    assert REFERENCE_CONFIG.n_heads * REFERENCE_CONFIG.head_dim == REFERENCE_CONFIG.d_model


def test_gqa_grouping_is_even():
    """GQA needs each KV head shared by a whole number of query heads (12/4 = 3)."""
    assert REFERENCE_CONFIG.n_heads % REFERENCE_CONFIG.n_kv_heads == 0
    assert REFERENCE_CONFIG.n_heads // REFERENCE_CONFIG.n_kv_heads == 3


def test_invalid_config_is_rejected():
    """A config whose heads don't tile d_model is a bug, not a valid variant."""
    with pytest.raises(ValueError):
        ModelConfig(**{**FROZEN_VALUES, "n_heads": 7})


def test_kv_heads_exceeding_query_heads_is_rejected():
    with pytest.raises(ValueError):
        ModelConfig(**{**FROZEN_VALUES, "n_kv_heads": 16})


# --- Parameter count -------------------------------------------------------
#
# Hand count for the frozen config, tied output head (PRD §3.1):
#
#   embeddings   16000 x 768                        = 12,288,000
#   per layer:
#     q_proj     768 x (12*64)                      =    589,824
#     k_proj     768 x (4*64)                       =    196,608
#     v_proj     768 x (4*64)                       =    196,608
#     o_proj     768 x 768                          =    589,824
#     gate/up    2 x (768 x 2048)                   =  3,145,728
#     down       2048 x 768                         =  1,572,864
#     2 RMSNorms 2 x 768                            =      1,536
#                                                     -----------
#                                                      6,292,992
#   x 12 layers                                     = 75,515,904
#   final RMSNorm                                   =        768
#                                                     -----------
#   total (tied)                                     87,804,672
#
# Untied (a separate 16000 x 768 head) would be 100,092,672 -- which is where
# the PRD's "~100M" headline and its "tying saves ~12M" note both come from.

EXPECTED_TIED_PARAMS = 87_804_672
EXPECTED_UNTIED_PARAMS = 100_092_672


def test_parameter_count_matches_hand_count():
    assert count_parameters(REFERENCE_CONFIG) == EXPECTED_TIED_PARAMS


def test_untied_parameter_count_matches_hand_count():
    assert count_parameters(REFERENCE_CONFIG, tied_embeddings=False) == EXPECTED_UNTIED_PARAMS


def test_tying_saves_one_embedding_table():
    """PRD §3.1: 'Output head tied with embedding table -- saves ~12M params.'"""
    saved = EXPECTED_UNTIED_PARAMS - EXPECTED_TIED_PARAMS
    assert saved == REFERENCE_CONFIG.vocab_size * REFERENCE_CONFIG.d_model
    assert 11e6 < saved < 13e6


def test_parameter_count_is_in_the_100m_class():
    """The PRD's headline size. A loose band -- the exact assert is above."""
    assert 80e6 < count_parameters(REFERENCE_CONFIG) < 110e6
