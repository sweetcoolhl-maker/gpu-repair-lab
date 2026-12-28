"""Explore complete small DP readiness masks and grouped TP controls."""

import asyncio
from collections import defaultdict
from types import SimpleNamespace
from contextlib import nullcontext
import threading
from .fixture import save


def instrument(m, ranks):
    """Use the upstream release/resume methods and gate with CPU device callbacks."""
    tls = threading.local()
    m.control_request_all_gather_object = lambda value: tls.gather(value)
    m.control_request_barrier = lambda: tls.gather(True)
    m.torch = SimpleNamespace(
        get_device_module=lambda: SimpleNamespace(synchronize=lambda: None), inference_mode=nullcontext
    )
    log = []
    gates = []
    for index, r in enumerate(ranks):
        # Worker callbacks; the TP gather is the upstream test's thread barrier.
        def pause(tag, i=index):
            log.append(('pause', i, tag))

        def resume(tag, i=index):
            log.append(('resume', i, tag))

        u = SimpleNamespace(
            scheduler=None,
            offload_tags=r._offload_tags,
            flush_cache=lambda: None,
            memory_saver_adapter=SimpleNamespace(enabled=True, pause=pause, resume=resume),
            _select_runners=lambda: [],
            is_fully_idle=lambda **kw: True,
        )

        def release(req, r=r, u=u):
            tls.gather = r._all_gather_object
            return m.SchedulerWeightUpdaterManager.release_memory_occupation(u, req)

        def restore(req, r=r, u=u):
            tls.gather = r._all_gather_object
            return m.SchedulerWeightUpdaterManager.resume_memory_occupation(u, req)

        gates.append(m.KVReleaseGate(offload_tags=r._offload_tags))
        r._release_memory_occupation = release
        r._resume_memory_occupation = restore
    return log, gates


def run(m, arm, scenario, dp, tp, mask):
    ready = [bool(mask & (1 << i)) for i in range(dp)]
    t, ranks, calls = m._server(*ready, tp_size=tp)
    if scenario != 'tp_failure':
        log, gates = instrument(m, ranks)
    else:
        log, gates = [], []
    states = m.CheckpointState
    action = m.CheckpointReqType
    mixin = m.TokenizerControlMixin
    if scenario == 'tp_failure':
        failed_rank = mask

        def fail(req):
            raise RuntimeError('release error')

        ranks[failed_rank]._release_memory_occupation = fail
        for r in ranks:
            r._is_fully_idle.return_value = True
    if scenario == 'disabled':
        for r in ranks:
            r._enable_memory_saver = False

    def progress():
        for r in ranks:
            r._is_fully_idle.return_value = True
        m._on_ranks(*(r.check_pending for r in ranks))

    def current():
        return '/'.join(r.state.value for r in ranks)

    def observe():
        return asyncio.run(mixin.checkpoint_state(t)).state.value

    if scenario not in ('disabled', 'running'):
        if scenario == 'old_restore':
            assert m._prepare(t).state == states.PREPARED
            assert m._restore(t).state == states.RUNNING
        m._prepare(t)
    if scenario == 'redeliver':
        # A previous call reached just one DP group.
        req = m.CheckpointReqInput(req_type=action.RESTORE)
        m._on_ranks(*(lambda r=r: r.handle(req) for r in ranks[:tp]))
    before = observe()
    calls.clear()
    log.clear()
    requests = []
    original = t.checkpoint_communicator

    async def trace(obj):
        requests.append(obj.req_type.name)
        result = await original(obj)
        if scenario == 'progress' and len(requests) == 1:
            progress()
        return result

    t.checkpoint_communicator = trace
    t.checkpoint_restore = lambda: mixin.checkpoint_restore(t)
    m._global_state = SimpleNamespace(tokenizer_manager=t)
    initial = current()
    start_closed = sum(g.closed for g in gates)
    sent = True
    if arm == 'client' and observe() in ('preparing', 'failed'):
        sent = False
    if scenario == 'stale_poll':
        # Another owner completed that cycle and started the next after a positive client poll.
        t.checkpoint_communicator = original
        assert m._restore(t).state == states.RUNNING
        for r in ranks[tp:]:
            r._is_fully_idle.return_value = False
        assert m._prepare(t).state == states.PREPARING
        before = observe()
        initial = current()
        start_closed = sum(g.closed for g in gates)
        calls.clear()
        log.clear()
        t.checkpoint_communicator = trace
    reply = asyncio.run(m.checkpoint_restore()) if sent else None
    code = int(reply.status_code) if sent else 'skip'
    after = current()
    path = '/'.join(requests)
    resumes = calls.count('resume_kv') + sum(x[0] == 'resume' for x in log)
    end_closed = sum(g.closed for g in gates)
    continued = calls.count('continue')
    t.checkpoint_communicator = original
    progress()
    final = observe()
    # The real status route uses a different status mapping from restore.
    t.checkpoint_state = lambda: mixin.checkpoint_state(t)
    status = int(asyncio.run(m.checkpoint_status()).status_code)
    if gates and scenario != "progress":
        assert start_closed - end_closed == resumes
    if gates:
        assert all(e[2] == "kv_cache" for e in log)
    retry = 'na'
    if scenario in ('progress', 'mixed', 'all_wait', 'stale_poll'):
        retry = m._restore(t).state.value
    return dict(
        case=scenario,
        dp=dp,
        tp=tp,
        index=mask,
        arm=arm,
        before=before,
        initial=initial,
        route_status=code,
        requests=path,
        fanouts=path.count('/') + 1,
        kv_before=start_closed if gates else '',
        kv_after=end_closed if gates else '',
        resumed=resumes,
        continued=continued,
        after=after,
        settled=final,
        status_after_drain=status,
        next_explicit_restore=retry,
    )


def matrix(modules, folder):
    cases = []
    for dp in (2, 3, 4):
        for tp in (1, 2):
            last = (1 << dp) - 1
            for mask in range(1, last):
                cases.append(('mixed', dp, tp, mask))
            for i in range(dp * tp):
                cases.append(('tp_failure', dp, tp, i))
            for name in (
                'ready',
                'all_wait',
                'running',
                'disabled',
                'progress',
                'old_restore',
                'redeliver',
                'stale_poll',
            ):
                cases.append(
                    (name, dp, tp, 0 if name == 'all_wait' else 1 if name == 'progress' else last)
                )
    rows = []
    by = defaultdict(list)
    for scenario, dp, tp, mask in cases:
        for arm, m in zip(('stock', 'client', 'patch'), (modules[0], modules[0], modules[2])):
            row = run(m, arm, scenario, dp, tp, mask)
            rows.append(row)
            by[scenario, arm].append(row)
    summary = []
    for (scenario, arm), rs in by.items():
        summary.append(
            dict(
                case=scenario,
                arm=arm,
                n=len(rs),
                refused=sum(r['route_status'] == 400 for r in rs),
                client_skip=sum(r['route_status'] == 'skip' for r in rs),
                refusal_resumed=sum(r['route_status'] == 400 and r['resumed'] > 0 for r in rs),
                resume_calls=sum(r['resumed'] for r in rs),
                fanouts=sum(r['fanouts'] for r in rs),
                prepared=sum(r['settled'] == 'prepared' for r in rs),
                running=sum(r['settled'] == 'running' for r in rs),
                restoring=sum(r['settled'] == 'restoring' for r in rs),
                failed=sum(r['settled'] == 'failed' for r in rs),
            )
        )
    save(folder, 'cases.csv', rows)
    save(folder, 'groups.csv', summary)
    return rows
