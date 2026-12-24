"""Exact-success pass@k; never confuse it with average sample accuracy."""
import math


def pass_at_k(n, c, k):
    if not (0 <= c <= n and 1 <= k <= n):
        raise ValueError('Require 0 <= successes <= samples and 1 <= k <= samples')
    if n-c < k:
        return 1.
    return 1.-math.comb(n-c,k)/math.comb(n,k)


def summarize_question(outcomes, n):
    if len(outcomes) != n or {x['sample'] for x in outcomes} != set(range(n)):
        raise ValueError('Missing or duplicated independent samples')
    if any(x.get('error') is not None for x in outcomes):
        raise ValueError('Verifier errors cannot be silently scored as incorrect')
    successes = sum(x['reward']==1. for x in outcomes)
    return {'samples':n,'successes':successes,
            'pass_at_k':{str(k):pass_at_k(n,successes,k) for k in [1,2,4,8,16] if k<=n},
            'average_reward':sum(x['reward'] for x in outcomes)/n,
            'completion_tokens':sum(x['completion_tokens'] for x in outcomes),
            'truncated':sum(x['finish_reason']=='length' for x in outcomes)}
