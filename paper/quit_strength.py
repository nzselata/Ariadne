"""Are testers who leave weaker than those who stay? (1) by rank; (2) a tester's OTHER pods against how early they left this one."""
import csv, collections, numpy as np
R=list(csv.DictReader(open('data/human_pods.tsv',encoding='utf8'),delimiter='\t'))
for r in R:
    r['w'],r['l'],r['gw'],r['gl']=(int(r[k]) for k in('rounds_tester','rounds_agent','games_tester','games_agent')); r['n']=r['w']+r['l']; r['rank']=r['tester'].rsplit(' ',1)[0]
print('ended:',collections.Counter(r['ended'] for r in R))
G=lambda q:(sum(r['w'] for r in q)/max(1,sum(r['n'] for r in q)), sum(r['gw'] for r in q)/max(1,sum(r['gw']+r['gl'] for r in q)))
print('\nby rank: pods, mean matches, played all 7, tester match share, game share')
for k in('Mythic','Diamond','Platinum','Gold','Silver','Bronze','Declined'):
    q=[r for r in R if r['rank']==k]; print(f"{k:9}{len(q):4} {np.mean([r['n'] for r in q]):5.2f} {np.mean([r['n']>=7 for r in q]):5.0%} {G(q)[0]:6.0%} {G(q)[1]:6.0%}")
by=collections.defaultdict(list); [by[r['tester']].append(r) for r in R]
multi={t:q for t,q in by.items() if len(q)>1}; print('\ntesters with 2+ pods:',len(multi),'pods',sum(map(len,multi.values())))
for name,keep in(('all',lambda r:True),('below Mythic',lambda r:r['rank'] not in('Mythic','Declined'))):
    X=[]
    for t,q in multi.items():
        for r in q:
            o=[x for x in q if x is not r]
            if keep(r) and sum(x['gw']+x['gl'] for x in o)>=4: X.append((r['n'],G(o)[1],G(o)[0],t))
    n=np.array([x[0] for x in X]); g=np.array([x[1] for x in X]); m=np.array([x[2] for x in X]); T=np.array([x[3] for x in X])
    early=n<=2; late=n>=5
    f=lambda i:(g[i][early[i]].mean()-g[i][late[i]].mean(), np.corrcoef(n[i],g[i])[0,1])
    rng=np.random.default_rng(1); u=np.unique(T); idx=[np.flatnonzero(T==k) for k in u]
    B=np.array([f(np.concatenate([idx[j] for j in rng.integers(0,len(u),len(u))])) for _ in range(3000)]); q=np.nanpercentile(B,[2.5,97.5],axis=0)
    a=f(np.arange(len(n)))
    print(f"{name}: pods {len(n)} testers {len(u)} | game share in OTHER pods: left by match 2 {g[early].mean():.0%} (n={early.sum()}), stayed 5+ {g[late].mean():.0%} (n={late.sum()}), diff {a[0]:+.3f} [{q[0,0]:+.3f},{q[1,0]:+.3f}]; corr(matches played, other pods) {a[1]:+.2f} [{q[0,1]:+.2f},{q[1,1]:+.2f}]")
print('\nsame score, first match lost: left at once vs played on, share who took a game off us in it')
q=[r for r in R if r['n']==1 and r['l']==1]; print('left at 0-1:',len(q),'took a game',f"{np.mean([r['gw']>0 for r in q]):.0%}")
