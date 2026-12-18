"""Combine learned tracking and a common change hypothesis across relations.

The evidence codec and transition noise are explicit structural priors.
The model sees no change flag, regime label, query answer or source index.
"""
from .bank_revision import HAZARD, K, NOISE


def hypotheses(torch, hist):
    # Source-conditional probability of the observed label given all
    # competing proposals. Each likelihood is positive by construction.
    match = hist.double()
    likelihood = (1-NOISE)*match+(NOISE/(K-1))*(match.sum(-1, keepdim=True)-match)
    log_obs = likelihood.log()
    prefix = log_obs.cumsum(2)
    suffix = log_obs.flip(2).cumsum(2).flip(2)
    # A permanent source or one jump at any internal boundary. Exclude
    # self-transitions from the latter and integrate the previous source.
    old = prefix[:, :, :-1, :, None]
    eye = torch.eye(K, dtype=torch.bool)
    import math
    jump = old.masked_fill(eye, -torch.inf).logsumexp(-2) - math.log(K*(K-1))
    joint = jump + suffix[:, :, 1:]
    static = prefix[:, :, -1] - math.log(K)
    # Same Markov model as the initial exact filter. Track evidence as
    # well as conditional beliefs to infer the regime from context.
    state = torch.full_like(static, 1/K)
    log_z = torch.zeros_like(static[..., 0])
    for obs in likelihood.unbind(2):
        predicted = state*(1-HAZARD)+(1-state)*(HAZARD/(K-1))
        unnorm = predicted*obs
        z = unnorm.sum(-1)
        log_z += z.log()
        state = unnorm/z[..., None]
    evidence = torch.cat((static.logsumexp(-1, keepdim=True),
                          log_z[..., None], joint.logsumexp(-1)), dim=-1)
    # Equal mass on static, Markov and single change, uniform change time.
    prior = torch.zeros_like(evidence)
    prior[:, :, 2:] = -math.log(joint.shape[2])
    conditional = torch.cat((static.softmax(-1).unsqueeze(2),
                             state.unsqueeze(2), joint.softmax(-1)), dim=2)
    return evidence, prior, conditional


def revise(torch, hist, logits):
    likelihood, prior, cond = hypotheses(torch, hist)
    shared = (prior + likelihood.sum(1, keepdim=True)).softmax(-1)
    separate = (prior + likelihood).softmax(-1)
    # Shift only the OTHER relations' evidence. Keep the focal relation
    # and its source conditionals fixed to isolate cross-relation signal.
    peers = likelihood.sum(1, keepdim=True)-likelihood
    mismatched = (prior+likelihood+peers.roll(1, 0)).softmax(-1)
    learned = cond.clone()
    learned[:, :, 1] = logits.double().softmax(-1)
    def mix(weights, distributions):
        result = (weights[..., None]*distributions).sum(2)
        torch.testing.assert_close(result.sum(-1), torch.ones_like(result[..., 0]))
        return result
    return dict(hybrid=mix(shared, learned), local=mix(separate, learned),
                mismatched=mix(mismatched, learned), analytic=mix(shared, cond))
