"""Tiny causal grouped-query attention check. CPU only, no latency claims."""

from io import BytesIO
import torch


def check(seed):
    torch.manual_seed(seed)
    length, heads, groups, dim = 64, 4, 2, 8
    width = heads * dim

    def matrix(n, m):
        return torch.randn(n, m, dtype=torch.float64) / (n**0.5)

    embed, position = matrix(53, width), matrix(length, width)
    q, k, v = matrix(width, width), matrix(width, groups * dim), matrix(width, groups * dim)
    project = matrix(width, 53)

    def step(token, kv):
        i = kv.shape[1]
        x = embed[token] + position[i]
        query = (x @ q).reshape(heads, dim)
        pair = torch.stack([x @ k, x @ v]).reshape(2, 1, groups, dim)
        state = torch.cat([kv, pair], dim=1)
        keys, values = state.repeat_interleave(heads // groups, dim=2)
        scores = (keys * query).sum(-1) / (dim**0.5)
        y = (scores.softmax(0).unsqueeze(-1) * values).sum(0)
        logits = (x + y.flatten()) @ project
        return state, logits

    namespace = (seed, 'tiny-gqa', 9)

    def load(body, n, identity):
        payload = torch.load(BytesIO(body), map_location='cpu', weights_only=True)
        kv = payload['kv']
        if payload['identity'] != identity or kv.shape != (2, n, groups, dim):
            raise ValueError('incompatible prefix')
        return kv

    def build(tokens):
        state = torch.empty(2, 0, groups, dim, dtype=torch.float64)
        for token in tokens:
            state, y = step(token, state)
        return state, y

    prompt = torch.randint(0, 53, (13,)).tolist()

    def run(mode, cut):
        state, y = build(prompt)
        out = []
        for i in range(32):
            token = int(y.argmax())
            out.append(token)
            if i + 1 == cut and mode != 'base':
                prefix = prompt + out[:-1]
                if mode == 'reset':
                    state, _ = build(prefix)
                else:
                    f = BytesIO()
                    torch.save({'kv': state, 'identity': namespace}, f)
                    b = f.getvalue()
                    del state
                    for n, identity in [
                        (len(prefix) + 1, namespace),
                        (len(prefix), (seed, 'tiny-gqa', 10)),
                        (len(prefix), (seed + 1, 'tiny-gqa', 9)),
                    ]:
                        try:
                            load(b, n, identity)
                        except ValueError:
                            continue
                        raise AssertionError('accepted wrong prefix length, epoch or weights')
                    state = load(b, len(prefix), namespace)
            state, y = step(token, state)
        return out, state, y

    ids, kv, y = run('base', 0)
    for when in (1, 7, 16, 31):
        for mode in ('reset', 'copy'):
            found, cache, logits = run(mode, when)
            assert ids == found and torch.equal(cache, kv) and torch.equal(y, logits)


if __name__ == '__main__':
    torch.set_num_threads(1)
    for s in range(8):
        check(s)
    print('CPU GQA: 64 continuations identical, 96 incompatible receipts rejected')
