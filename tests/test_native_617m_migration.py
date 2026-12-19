from pathlib import Path
import json
import zipfile


def test_native_dataset_registry_and_quarantine():
    registry = json.loads(Path("vincent/neural_fusion/frontier_dataset_registry.json").read_text())
    assert len(registry["datasets"]) == 29
    assert all(item.get("training_approved") is False for item in registry["datasets"])


def test_actual_617m_exploratory_receipt_is_not_promotion():
    receipt = json.loads(Path("docs/research_intelligence/receipts/1069911621680495-exploratory-followup.json").read_text())
    report = receipt["run"]["reports"][0]["report"]
    metrics = report["quality_gate"]["metrics"]
    assert metrics["actual_model"] is True
    assert metrics["full_parameters"] == 617426443
    assert metrics["optimizer_steps"] == 12
    assert metrics["parent_unchanged"] is True
    assert metrics["weights_moments_clocks_rng_exact"] is True
    assert metrics["candidate_eligible"] is False
    assert metrics["persistent_candidate"] is False
    assert metrics["acceptance_opened"] is False
    assert metrics["promotion_allowed"] is False
    assert metrics["dev_answer_after"] == 0


def test_cross_system_mechanisms_default_off():
    from vincent.cross_system.config import IntegrationConfig
    config = IntegrationConfig()
    assert config.enabled
    assert all(value is False for value in config.enabled.values())


def test_public_source_archive_contains_no_model_weights():
    path = Path("Vincent_V9B_R1.zip")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
    forbidden = (".pt", ".pth", ".bin", ".safetensors", ".ckpt", ".model", ".npz")
    assert not any(name.lower().endswith(forbidden) for name in names)


def test_vercel_deployments_remain_disabled():
    config = json.loads(Path("vercel.json").read_text())
    assert config["git"]["deploymentEnabled"] is False

def test_actual_full_graph_inventory_and_training_receipts():
    inventory = json.loads(Path("docs/research_intelligence/receipts/actual-inventory.json").read_text())
    inv = inventory["reports"][0]["report"]["quality_gate"]["metrics"]
    assert inv["actual_model"] is True
    assert inv["full_network_elements"] == 617426443
    assert inv["native_banks"] == 27
    assert inv["native_expansion_blocks"] == 56
    assert inv["parent_unchanged"] is True
    assert inv["optimizer_steps"] == 0

    trained = json.loads(Path("docs/research_intelligence/receipts/815314181418037-actual-training.json").read_text())
    assert trained["actual_model"] is True
    assert trained["optimizer_steps"] == 8
    assert trained["all_520_tensors_changed"] is True
    assert trained["parent_unchanged"] is True
    assert trained["generated_after"] == {"correct": 0, "total": 2}
    assert trained["promotion_allowed"] is False
