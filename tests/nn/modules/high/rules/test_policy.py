import pytest
import torch
from torch.utils.data import DataLoader

from torch_concepts.annotations import Annotations
from torch_concepts.nn import ConceptMemoryReasonerTS, TemporalCMRLearner
from torch_concepts.nn.modules.high.rules import (
    Always,
    And,
    Atom,
    Eventually,
    FormulaPolicy,
    FormulaSampler,
    Grammar,
    Or,
    PolicyRuleDecoder,
    RuleDraws,
    SemanticEmbedding,
    per_draw_task_loss,
    pretrain_policy,
    random_traces,
    reconstruction_quality,
    reinforce_loss,
    robustness,
    simplified_size,
)

T, C = 20, 2
A, B = Atom(0, 0.5), Atom(1, 0.5)


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    grammar = Grammar.for_traces(C, T, n_offsets=5, max_depth=3)
    sampler = FormulaSampler(grammar, generator=torch.Generator().manual_seed(0))
    formulas = sampler.sample_many(400)
    embedding = SemanticEmbedding(random_traces(64, T, C), dim=8).fit(formulas)
    policy = FormulaPolicy(grammar, 8, hidden_size=32, token_size=16)
    return grammar, sampler, formulas, embedding, policy


def annotations():
    return Annotations(labels=["a", "b"], cardinalities=[1, 1], types=["binary", "binary"])


# --- embedding ---------------------------------------------------------------

def test_embedding_is_semantic(setup):
    _, _, _, embedding, _ = setup
    z = embedding([And(A, B), And(B, A), Or(A, B)])
    assert z.shape == (3, 8)
    assert torch.allclose(z[0], z[1])
    assert not torch.allclose(z[0], z[2])
    similarity = embedding.similarity([And(A, B)], [And(B, A), Or(A, B)])
    assert similarity[0, 0] == pytest.approx(1.0, abs=1e-5)
    assert similarity[0, 1] < 0.9


def test_embedding_needs_fit():
    embedding = SemanticEmbedding(random_traces(16, T, C), dim=4)
    with pytest.raises(RuntimeError, match="fit"):
        embedding([A])


@pytest.mark.parametrize("kind", ["binary", "continuous"])
def test_random_traces(kind):
    x = random_traces(10, 15, 3, kind=kind, generator=torch.Generator().manual_seed(0))
    assert x.shape == (10, 15, 3)
    assert x.min() >= 0 and x.max() <= 1


# --- policy ------------------------------------------------------------------

def test_sampled_log_prob_matches_scoring(setup):
    _, _, _, _, policy = setup
    z = torch.randn(6, 8)
    sample = policy.sample(z, generator=torch.Generator().manual_seed(1))
    assert len(sample.formulas) == 6
    assert torch.allclose(sample.log_prob, policy.log_prob(z, sample.formulas), atol=1e-5)
    assert (sample.log_prob <= 0).all() and (sample.entropy >= 0).all()
    # every decoded formula fits the traces
    robustness(sample.formulas, random_traces(2, T, C))


def test_log_prob_has_gradient_to_z(setup):
    _, _, formulas, _, policy = setup
    z = torch.randn(3, 8, requires_grad=True)
    policy.log_prob(z, formulas[:3]).sum().backward()
    assert z.grad.abs().sum() > 0


def test_pretraining_reduces_nll_and_reconstructs(setup):
    grammar, _, formulas, embedding, _ = setup
    torch.manual_seed(0)
    policy = FormulaPolicy(grammar, 8, hidden_size=64, token_size=16)
    before = reconstruction_quality(policy, embedding, formulas[:100])["similarity"]
    history = pretrain_policy(policy, embedding, formulas, epochs=15, batch_size=64)
    assert history[-1] < 0.75 * history[0]
    quality = reconstruction_quality(policy, embedding, formulas[:100])
    assert quality["similarity"] > before
    assert quality["canonical"] >= quality["exact"]


# --- REINFORCE ---------------------------------------------------------------

def draws(log_prob):
    tasks, rules, k = log_prob.shape
    return RuleDraws(torch.zeros(1, tasks, k), log_prob, torch.zeros_like(log_prob), [])


def test_reinforce_raises_better_draws():
    log_prob = torch.zeros(1, 1, 4, requires_grad=True)
    losses = torch.tensor([[[0.1, 0.5, 0.9, 0.5]]])  # (batch, tasks, K)
    loss = reinforce_loss(losses, torch.ones(1, 1, 1), draws(log_prob), entropy_weight=0.0)
    loss.backward()
    gradient = log_prob.grad.flatten()
    assert gradient[0] < 0 < gradient[2]  # descending raises the best, lowers the worst
    assert gradient.sum().abs() < 1e-6  # leave-one-out baselines centre the advantages


def test_reinforce_credits_each_rule_with_its_samples():
    log_prob = torch.zeros(1, 2, 2, requires_grad=True)
    # sample 0 selects rule 0, sample 1 rule 1; only sample 1 tells the draws apart
    selection = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]])
    losses = torch.tensor([[[0.5, 0.5]], [[0.1, 0.9]]])
    reinforce_loss(losses, selection, draws(log_prob), entropy_weight=0.0, normalize=False).backward()
    assert torch.allclose(log_prob.grad[0, 0], torch.zeros(2))
    assert log_prob.grad[0, 1, 0] < 0 < log_prob.grad[0, 1, 1]


def test_size_penalty_prefers_shorter_rules_at_equal_loss():
    log_prob = torch.zeros(1, 1, 2, requires_grad=True)
    out = RuleDraws(torch.zeros(1, 1, 2), log_prob, torch.zeros_like(log_prob), [],
                    sizes=torch.tensor([[[1.0, 9.0]]]))
    losses = torch.full((1, 1, 2), 0.5)
    reinforce_loss(losses, torch.ones(1, 1, 1), out, entropy_weight=0.0,
                   size_weight=0.01).backward()
    assert log_prob.grad[0, 0, 0] < 0 < log_prob.grad[0, 0, 1]
    with pytest.raises(ValueError, match="sizes"):
        reinforce_loss(losses, torch.ones(1, 1, 1), draws(log_prob), size_weight=0.01)


def test_reinforce_needs_two_draws():
    with pytest.raises(ValueError, match="at least 2"):
        reinforce_loss(torch.zeros(1, 1, 1), torch.ones(1, 1, 1), draws(torch.zeros(1, 1, 1)))


def test_policy_rule_decoder_shapes(setup):
    _, sampler, _, embedding, policy = setup
    decoder = PolicyRuleDecoder(annotations(), ["t1", "t2"], 3, policy,
                                embedding=embedding, sampler=sampler, n_samples=4)
    x = random_traces(5, T, C)
    selection = torch.softmax(torch.randn(5, 2, 3), -1)
    tasks, rho, satisfaction, out = decoder(x, selection)
    assert tasks.shape == (5, 2) and rho.shape == (5, 2, 3, 4)
    assert out.task_probabilities.shape == (5, 2, 4) and out.log_prob.shape == (2, 3, 4)
    assert len(out.formulas) == 2 * 3 * 4
    assert out.sizes.shape == (2, 3, 4)
    assert out.sizes.flatten().tolist() == [simplified_size(f) for f in out.formulas]
    decoder.eval()
    tasks, rho, satisfaction, out = decoder(x, selection)
    assert out is None and rho.shape == (5, 2, 3)
    rules = decoder.export_rules()
    assert len(rules) == 6 and {r["task"] for r in rules} == {"t1", "t2"}
    assert all(isinstance(r["text"], str) for r in rules)
    zeros = torch.zeros(2, 3, 4)
    loss = per_draw_task_loss(RuleDraws(torch.full((5, 2, 4), 0.5), zeros, zeros, []),
                              torch.ones(5, 2))
    assert loss.shape == (5, 2, 4)
    assert torch.allclose(loss, torch.full_like(loss, 0.6931), atol=1e-4)


def test_reinforce_learns_a_hidden_rule(setup):
    """The rule memory finds a formula that separates labels made by G(not a)."""
    grammar, sampler, formulas, embedding, _ = setup
    torch.manual_seed(0)
    policy = FormulaPolicy(grammar, 8, hidden_size=64, token_size=16)
    pretrain_policy(policy, embedding, formulas, epochs=15, batch_size=64)
    decoder = PolicyRuleDecoder(annotations(), ["task"], 1, policy, embedding=embedding,
                                sampler=sampler, n_samples=12)
    x = random_traces(256, T, C, generator=torch.Generator().manual_seed(5))
    y = (robustness([Always(Atom(0, 0.5, above=False), 0, None)], x) >= 0).float()
    selection = torch.ones(256, 1, 1)

    def accuracy():
        decoder.eval()
        probabilities = decoder(x, selection)[0].tensor
        decoder.train()
        return ((probabilities >= 0.5).float() == y).float().mean().item()

    start = accuracy()
    optimizer = torch.optim.Adam([decoder.rule_embeddings], lr=0.05)
    for _ in range(150):
        _, _, _, out = decoder(x, selection)
        loss = reinforce_loss(per_draw_task_loss(out, y), selection, out)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert accuracy() > max(start, 0.85)


def test_cmr_trains_with_a_policy_rule_decoder(setup):
    _, sampler, _, embedding, policy = setup
    decoder = PolicyRuleDecoder(annotations(), ["t1"], 2, policy, embedding=embedding,
                                sampler=sampler, n_samples=3)
    model = ConceptMemoryReasonerTS(
        input_size=3, annotations=annotations(), task_names=["t1"], n_rules=2,
        latent_size=8, rule_decoder=decoder,
    )
    batches = [{
        "inputs": {"x": torch.randn(4, T, 3)},
        "temporal_concepts": random_traces(4, T, C),
        "robustness": torch.randn(4, 1),
    } for _ in range(2)]
    learner = TemporalCMRLearner(model, size_weight=0.01)
    output = model(batches[0]["inputs"]["x"])
    assert output.rule_draws is not None
    before = decoder.rule_embeddings.detach().clone()
    loss = learner._step(batches[0], "train")
    loss.backward()
    assert decoder.rule_embeddings.grad.abs().sum() > 0
    assert model.concept_head.weight.grad.abs().sum() > 0
    model.eval()
    assert model(batches[0]["inputs"]["x"]).rule_draws is None
    assert torch.equal(decoder.rule_embeddings.detach(), before)
    model.train()

    import pytorch_lightning as pl
    trainer = pl.Trainer(max_epochs=1, logger=False, enable_checkpointing=False,
                         enable_progress_bar=False, enable_model_summary=False)
    loader = DataLoader(batches, batch_size=None)
    trainer.fit(learner, loader, loader)
    assert "train/policy_loss" in trainer.callback_metrics
    assert "train/rule_size" in trainer.callback_metrics


def test_cmr_rejects_conflicting_decoders(setup):
    _, _, _, _, policy = setup
    decoder = PolicyRuleDecoder(annotations(), ["t1"], 2, policy)
    with pytest.raises(ValueError, match="n_rules"):
        ConceptMemoryReasonerTS(input_size=3, annotations=annotations(), task_names=["t1"],
                                n_rules=3, rule_decoder=decoder)
    with pytest.raises(ValueError, match="one of"):
        ConceptMemoryReasonerTS(input_size=3, annotations=annotations(), task_names=["t1"],
                                n_rules=2, rule_decoder=decoder,
                                rule_specs=[dict(name="r", task="t1", kind="always_not",
                                                 predicate=dict(concept="a"))])
