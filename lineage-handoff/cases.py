"""Controlled changes to source groups. No clinical, user or private records."""
NAMES = ('add_related','rename_other_item','move_outside','add_outside','remove_other_item',
         'revoke_outside','new_train_sibling','nested_validation','new_parent',
         'link_train_item','partial_revocation','missing_request')
SCHEDULES = {'ok':(), 'before':('before',), 'after':('after',), 'twice':('before','after')}


def group(star):
    return 'k'+str(star)


def cases(hosts):
    stars = [k for k, v in hosts.items() if len(v) >= 2]
    assert len(stars) >= 96
    for i, (first,second) in enumerate(zip(stars[:48],stars[48:96])):
        a,b,c = group(first),group(second),'external'+str(i)
        rows = []
        def add(source,item,parent,part='test'):
            return ('local',source,item,parent,part)
        for star,root in [(first,a),(second,b)]:
            for event in hosts[star]:
                rows.append(add(root,root+'-event'+str(event),root))
        first_id = rows[0][2]
        second_id = b+'-event'+str(hosts[second][0])
        step = a
        for j in range(1+i%4):
            src = a+'-derived'+str(j)
            rows.append(add(src,first_id+'-view'+str(j),step))
            step = src
        targets = (rows[-1][2],second_id)
        rows.extend([add(c,c+'-train',c,'train'),add(c+'-edit',c+'-crop',c,'train')])
        allowed = [a,b,c]
        changed = list(rows)
        new = list(allowed)
        family = i//4
        if family == 0:
            changed.append(add(a+'-extra',a+'-further',a))
        elif family == 1:
            changed[0] = add(a,a+'-renamed',a)
        elif family == 2:
            changed = [(*r[:4],'validation' if r[3] == c else r[4]) for r in rows]
        elif family == 3:
            changed.append(add('fresh','fresh-sample','fresh','train'))
            new.append('fresh')
        elif family == 4:
            changed.pop(0)
        elif family == 5:
            new.remove(c)
        elif family == 6:
            changed.append(add('alias','renamed',a,'train'))
        elif family == 7:
            changed.append(add('copy','derivative',step,'validation'))
        elif family == 8:
            changed = [add(r[1],r[2],b) if r[2]==targets[0] else r for r in rows]
        elif family == 9:
            changed[-1] = add(c+'-edit',c+'-crop',a,'train')
        elif family == 10:
            new = [a]
        elif family == 11:
            changed = [r for r in rows if r[2] != second_id]
        yield (NAMES[family], i, rows, allowed, targets, changed, new)
