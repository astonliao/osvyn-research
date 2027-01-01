"""Optional reconstruction of short proofs using a sequence of LP relaxations."""
import sys,highspy as hp,json
from cover import source,counts
rows,_=source()
ids=sorted(rows)
classes=sorted(counts(rows,ids),key=int)
for need,limit in [(1,20),(2,40)]:
 h=hp.Highs()
 for k,v in [('threads',1),('output_flag',False),('random_seed',317),('presolve','off')]: h.setOptionValue(k,v)
 x={i:h.addVariable(lb=0,ub=1,obj=1) for i in ids}
 for g in classes:h.addConstr(h.qsum(x[i] for i in ids if g in rows[i])>=need)
 S=1000000
 counter=0
 def proof(chosen,empty):
  global counter
  counter+=1
  assert counter<1201
  h.run()
  lp=h.getSolution()
  assert h.getModelStatus()==hp.HighsModelStatus.kOptimal
  if h.getObjectiveValue()>limit-1+1e-6:
   for den in [60,120,420,10000,S]:
    w={g:max(0,round(v*den)) for g,v in zip(classes,lp.row_dual)}
    lb=need*sum(w.values())
    for i in ids:
     if i in empty:continue
     delta=den-sum(w[g] for g in rows[i])
     lb+=delta if i in chosen else min(delta,0)
    if lb>(limit-1)*den:return [den]+[w[g] for g in classes]
  q=min(zip(lp.col_value,ids),key=lambda x: abs(.5-x[0]))
  assert 1e-6<q[0]<1-1e-6
  i=q[1]
  h.changeColBounds(x[i],1,1)
  yes=proof(chosen|{i},empty)
  h.changeColBounds(x[i],0,0)
  no=proof(chosen,empty|{i})
  h.changeColBounds(x[i],0,1)
  return [i,yes,no]
 tree=proof(set(),set())
 blob=json.dumps(tree,separators=(',',':'))
 print(need,limit,counter,len(blob),flush=True,file=sys.stderr)
 print(blob)
