"""Pin checks must reject unknown revisions before any model use."""

import pytest

from sce_poc import experiments


def test_required_vcs_revision_is_allowed():
    assert experiments._require_supported_sce_commit() == "7a842bc3961e6d2d660cfad6bbc834f0bcebc481"


@pytest.mark.parametrize("revision", ["unknown", "0" * 40, experiments.E02_DIAGNOSTIC_SCE_COMMIT, experiments.E02_ROLE_ENUM_SCE_COMMIT])
def test_other_revisions_rejected_before_adapter(monkeypatch, revision):
    monkeypatch.setattr(experiments, "_installed_sce_commit", lambda: revision)

    class ForbiddenAdapter:
        def __getattribute__(self, name):
            raise AssertionError("adapter must not be accessed")

    with pytest.raises(RuntimeError, match="refusing an unknown pin"):
        experiments.run_live_demo(ForbiddenAdapter(), live_authorized=False)
