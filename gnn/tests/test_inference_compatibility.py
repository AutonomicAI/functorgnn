"""Not a Contribution. Legacy ordering, commit replay, and benchmark contracts."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from functor_gnn.canonicalize import canonicalize_edge_attr, canonicalize_graph, normalize_adj
from functor_gnn.chemistry import toy_molecule_dataset
from functor_gnn.commit_store import CommitStore
from functor_gnn.inference import run_inference
from functor_gnn.model import FunctorGNN
from functor_gnn.projection import apply_projection_features, get_projection


def legacy_logits(model, graph, projection_id):
    x = apply_projection_features(graph["x"], get_projection(projection_id))
    # Freeze the old degree/norm/index algorithm independently of production.
    order = sorted(range(len(x)),
                   key=lambda i: (-graph["adj"][i].sum().item(), -x[i].norm().item(), i))
    perm = torch.tensor(order)
    edge = graph.get("edge_attr")
    with torch.no_grad():
        return model(x[perm], normalize_adj(graph["adj"][perm][:, perm]),
                     None if edge is None else edge[perm][:, perm])


@pytest.mark.parametrize("projection_id", [None, "assay_charge", "assay_aromaticity"])
@pytest.mark.parametrize("task", ["contains_hetero_atom", "esol"])
def test_frontloaded_inference_preserves_legacy_outputs_and_commit_replay(
        tmp_path, monkeypatch, projection_id, task):
    monkeypatch.setattr("functor_gnn.inference.log_inference_event", lambda record: None)
    graph = next(g for g in toy_molecule_dataset() if g["graph_id"] == "ethanol")
    graph["task"] = task
    torch.manual_seed(123)
    model = FunctorGNN(in_dim=graph["x"].shape[1], num_classes=1 if task == "esol" else 2)
    store = CommitStore(tmp_path / "commits")
    first_commit = store.commit(model)
    old_logits = legacy_logits(model, graph, projection_id)
    first = run_inference(model, store, first_commit, graph, seed=42, projection=projection_id)

    with torch.no_grad():
        model.head.bias.add_(10)
    second_commit = store.commit(model)
    run_inference(model, store, second_commit, graph, seed=17, projection="assay_size")
    replay = run_inference(model, store, first_commit, graph, seed=42, projection=projection_id)

    for key in first.keys() - {"run_id", "timestamp"}:
        assert first[key] == replay[key]
    if task == "esol":
        assert first["prediction"] == round(float(old_logits.view(-1)[0]), 8)
        assert "probs" not in first
    else:
        assert first["logits"] == [round(float(v), 8) for v in old_logits.tolist()]
    assert first["commit_id"] == first_commit
    assert first["projection_id"] == (projection_id or "default")


def test_benchmark_tensor_interface_does_not_require_restricted_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr("functor_gnn.inference.log_inference_event", lambda record: None)
    # Benchmark features are 10D, not the 13D restricted chemistry encoding.
    graph = {"x": torch.ones(2, 10), "adj": torch.tensor([[0., 1.], [1., 0.]]),
             "edge_attr": torch.zeros(2, 2, 4), "task": "bace"}
    model = FunctorGNN(in_dim=10)
    store = CommitStore(tmp_path / "commits")
    commit = store.commit(model)
    assert len(run_inference(model, store, commit, graph, seed=42)["probs"]) == 2


def test_legacy_order_permutates_all_edge_channels_consistently():
    graph = next(g for g in toy_molecule_dataset() if g["graph_id"] == "ethene")
    x, adj, perm = canonicalize_graph(graph["x"], graph["adj"])
    assert torch.equal(x, graph["x"][perm])
    assert torch.equal(adj, graph["adj"][perm][:, perm])
    assert torch.equal(canonicalize_edge_attr(graph["edge_attr"], perm),
                       graph["edge_attr"][perm][:, perm])
