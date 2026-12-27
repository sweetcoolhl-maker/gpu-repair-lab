"""Offline paired report. No external dependencies."""
import csv
import itertools
import statistics as st
import sys
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATIC = 'first pack best fgd large scarce typed watch eager large-watch active exact frontier'.split()
WAVES = 'full delta active exact frontier home hybrid stale'.split()
TRACES = ['default', 'gpuspec33']
SEEDS = list(range(101,113)) + list(range(201,205))
FAULTS = ['tenth','quarter','T4']
med = st.median


def require(condition, note):
    if not condition:
        raise ValueError(note)


def read(root, waves):
    groups = defaultdict(dict)
    arms = WAVES if waves else STATIC
    for name in TRACES:
        path = root / (name + ('-waves' if waves else '-plans') + '.csv')
        with path.open() as f:
            for r in csv.DictReader(f):
                a = r.pop('policy')
                key = r.pop('trace'), int(r.pop('seed')), int(r.pop('load')), r.pop('fault')
                layout = r.pop('layout')
                rep = int(r.pop('rep'))
                require(rep in (0,1) and a in arms and key[0]==name and
                        layout==('pack' if key[1]<200 else 'first'), key)
                require((a,rep) not in groups[key], 'duplicate')
                data = {k:int(v) for k,v in r.items() if k!='curve'}
                require(min(data.values())>=0 and data['ns']>0 and data['demand']>0,key)
                if waves:
                    c = list(map(int,r['curve'].strip('[]').split()))
                    require(len(c)==9 and c==sorted(c,reverse=True) and
                            c[0]==data['initial'] and c[-1]==data['final'] and
                            sum(c)==data['unserved_sum'] and c[0]<=data['demand'],key)
                    data['curve']=c
                else:
                    require(data['milli']<=data['upper']<=data['viable']<=data['demand']
                            and data['restored']+data['lost']<=data['jobs']
                            and data['typed_ok']<=data['typed']<=data['jobs'],key)
                groups[key][a,rep]=data
    require(set(groups)==set(itertools.product(TRACES,SEEDS,[75,90],FAULTS)),'missing cases')
    result={}
    for k,g in groups.items():
        require(len(g)==2*len(arms),k)
        require([a for a,r in g if r==0]==[a for a,r in reversed(list(g)) if r==1],k)
        for field in (['jobs','demand','initial'] if waves else
                      ['offered','packed','jobs','demand','typed','viable','upper']):
            require(len({v[field] for v in g.values()})==1,k)
        z={}
        for a in arms:
            x,y=g[a,0],g[a,1]
            require(all(x[f]==y[f] for f in x if f!='ns'),(k,a))
            z[a]=dict(x,ns=(x['ns']+y['ns'])/2)
        if waves:
            require(z['home']['final']==z['hybrid']['final']==0,k)
            require(all(z[a]['curve']==z['full']['curve'] for a in WAVES[1:5]),k)
            require(all(i<=j for i,j in zip(z['hybrid']['curve'],z['home']['curve'])),k)
        else:
            for a,b in [('watch','eager')]+[(c,'pack') for c in STATIC[-3:]]:
                require(all(z[a][f]==z[b][f] for f in ['milli','restored','typed_ok','lost']),k)
        result[k]=z
    return result


def paired(rows,metric):
    # Resample seeds, preserving both related trace variants and all cells within seed.
    by_seed=defaultdict(list)
    for k,z in rows.items():
        by_seed[k[1]].append(metric(z))
    vals=[v for group in by_seed.values() for v in group]
    means=[st.mean(g) for g in by_seed.values()]
    rng=random.Random(842)
    boots=sorted(sum(rng.choices(means,k=len(means)))/len(means) for _ in range(4000))
    return ('median %+.3f mean %+.3f [%+.3f,%+.3f] +/=/− %d/%d/%d' %
            (med(vals),st.mean(vals),boots[99],boots[3899],
             sum(x>0 for x in vals),vals.count(0),sum(x<0 for x in vals)))


def rate(z,a):
    return 100*z[a]['milli']/z[a]['demand']


def report(root):
    plans,waves=read(root,False),read(root,True)
    for k,r in waves.items():
        require(r['full']['initial']==plans[k]['pack']['demand']-plans[k]['pack']['milli'],k)
    print('Verified 192 paired cases, 4,992 initial plans and 3,072 wave runs.')
    for alt in [False,True]:
        p={k:v for k,v in plans.items() if (k[1]>=200)==alt}
        w={k:waves[k] for k in p}
        print('\n', 'alternate' if alt else 'main',len(p))
        print('mean case GPU%, pods%, constrained pod% where present, median ms')
        for a in STATIC:
            rs=[v[a] for v in p.values()]
            print(a,*(round(x,3) for x in (st.mean(rate(z,a) for z in p.values()),
                   st.mean(100*r['restored']/r['jobs'] for r in rs),
                   st.mean(100*r['typed_ok']/r['typed'] for r in rs if r['typed']),
                   med(r['ns'] for r in rs)/1e6)))
        print('watch gain in pp (positive helps)')
        for a in ['pack','large','scarce','typed','fgd']:
            print(a,paired(p,lambda z:rate(z,'watch')-rate(z,a)))
        print('time change % (negative helps)')
        for a,b in [('watch','eager'),('frontier','exact'),('frontier','active')]:
            print(a,b,paired(p,lambda z:100*(z[a]['ns']/z[b]['ns']-1)))
        print('extra probes watch:eager',paired(p,lambda z:100*(z['watch']['extra']/z['eager']['extra']-1)))
        for tr in TRACES:
            for load,fault in [(90,'quarter'),(75,'tenth')]:
                sub={k:z for k,z in p.items() if k[0]==tr and k[2:]==(load,fault)}
                print(tr,load,fault,'frontier:exact',paired(sub,lambda z:100*(z['frontier']['ns']/z['exact']['ns']-1)))
                print('medians packed%, pack%, viable%, upper%, active/exact/frontier ms',
                      *[round(med(100*v['pack'][f]/(6212000 if f=='packed' else v['pack']['demand']) for v in sub.values()),2)
                        for f in ['packed','milli','viable','upper']],
                      *[round(med(v[a]['ns']/1e6 for v in sub.values()),3) for a in ('active','exact','frontier')])
        active={k:z for k,z in w.items() if z['full']['initial']}
        print('waves with work',len(active),'nonempty at end',sum(v['full']['final']>0 for v in active.values()))
        for a in WAVES:
            print(a,'median ms',round(med(v[a]['ns']/1e6 for v in active.values()),4),
                  'mean shortfall waves',round(st.mean(v[a]['unserved_sum']/v[a]['initial'] for v in active.values()),4))
        for a,b in [('delta','full'),('frontier','exact'),('hybrid','delta')]:
            print(a,b,paired(active,lambda z:100*(z[a]['ns']/z[b]['ns']-1)))
        print('hybrid minus delta, normalized backlog',paired(active,lambda z:(z['hybrid']['unserved_sum']-z['delta']['unserved_sum'])/z['full']['initial']))
        for label,fn in [('worst-guard',lambda k:rate(p[k],'watch')-rate(p[k],'pack')),('largest-residue',lambda k:-w[k]['delta']['final'])]:
            k=min(p,key=fn)
            print(label,k,fn(k),w[k]['delta']['curve'],w[k]['hybrid']['curve'])




def challenge(root):
    methods = 'fifo typed affinity home hybrid retry'.split()
    for name in ['challenge','independent']:
        print('\n',name,'active only: policy, seeds with residue, sum final milli, mean final/initial %, mean post-wave shortfall %, median us, fallback waves')
        rows={}
        with (root/(name+'.csv')).open() as f:
            for row in csv.DictReader(f):
                key=(int(row['seed']),row['layout'],int(row['waves']),row['method'],int(row['rep']))
                require(key not in rows,key)
                rows[key]={k:int(v) for k,v in row.items() if k not in ('layout','method')}
        require(len(rows)==1728,name)
        for layout,steps in itertools.product(('pack','first'),(1,8,32)):
            def get(s,m,r=0):
                return rows[s,layout,steps,m,r]
            seeds=range(301,325)
            for s in seeds:
                ref=get(s,'fifo')
                if name=='challenge':
                    require(ref['packed']==rows[s,'pack',steps,'fifo',0]['packed'],s)
                for m in methods:
                    a,b=get(s,m),get(s,m,1)
                    require(all(a[k]==b[k] for k in a if k not in ('ns','rep')),m)
                    require(all(a[k]==ref[k] for k in ('packed','initial','demand')),s)
                    require(0<=a['final']<=a['initial']<=a['demand'],s)
                    require(a['initial']+steps*a['final']<=a['sum']<=(steps+1)*a['initial'],s)
                    if m in ('hybrid','home','retry'):
                        require(a['final']==0,s)
            active=[s for s in seeds if get(s,'fifo')['initial']]
            print(layout,steps,'active',len(active))
            if active:
                for m in methods:
                    group=[get(s,m) for s in active]
                    print(m,sum(x['final']>0 for x in group),sum(x['final'] for x in group),
                          round(100*st.mean(x['final']/x['initial'] for x in group),4),
                          round(100*st.mean((x['sum']/x['initial']-1)/steps for x in group),4),
                          round(med((get(s,m)['ns']+get(s,m,1)['ns'])/2000 for s in active),2),
                          sum(x['retries'] for x in group))




def validation(root):
    methods=['fifo','typed','hybrid','reserve-size','reserve-type']
    raw={}
    with (root/'validation.csv').open() as f:
        for row in csv.DictReader(f):
            k=row['layout'],int(row['seed']),row['order'],row['method'],int(row['rep'])
            require(k not in raw,k)
            raw[k]={v:int(row[v]) for v in ('initial','jobs','final','post_milli','post_jobs','ns')}
    require(len(raw)==1280,'validation')
    for layout in ('pack','first'):
        groups={}
        for s,o in itertools.product(range(401,433),('forward','reverse')):
            k=layout,s,o
            z=groups[k]={}
            for m in methods:
                a,b=[raw[k+(m,i)] for i in range(2)]
                require(all(a[f]==b[f] for f in a if f!='ns'),k)
                require(0<=a['final']<=a['initial'] and a['jobs']>0,k)
                require(m in methods[:2] or a['final']==0,k)
                z[m]=dict(a,gpu=12.5*a['post_milli']/a['initial'],pods=12.5*a['post_jobs']/a['jobs'],us=(a['ns']+b['ns'])/2000)
            for f in ('initial','jobs'):
                require(len({z[m][f] for m in methods})==1,k)
        print('validation',layout,'nonzero final cases, mean GPU and pod backlog %, median us')
        for m in methods:
            print(m,sum(z[m]['final']>0 for z in groups.values()),
                  *(round(st.mean(z[m][f] for z in groups.values()),4) for f in ['gpu','pods']),
                  round(med(z[m]['us'] for z in groups.values()),2))
        for b in ('hybrid','reserve-size','fifo'):
            for f in ('gpu','pods'):
                print('reserve-type minus',b,f,paired(groups,lambda z:z['reserve-type'][f]-z[b][f]))


if __name__=='__main__':
    source=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT
    report(source)
    challenge(source)
    validation(source)
