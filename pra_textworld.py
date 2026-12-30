#!/usr/bin/env python3
"""PRA-Field 0.1: coordinate-queryable, observation-fitted world memory for TextWorld.

Install: python -m pip install textworld==1.8.0
Generate: tw-make tw-cooking --recipe 1 --take 1 --go 6 --cook --cut --seed 41 --output game.z8
Run: python pra_textworld.py game.z8 --verbose

NOT an actual radiance renderer or end-to-end learned policy. This is a
NeRF-inspired neural field with a sparse grid basis, trainable logits, a masked
text projection, and a goal field solved by local value relaxation. Time is
addressable via sparse coefficient histories. The text projection and recipe
operators are handcrafted; no ground-truth game facts, templates, admissible
commands, recipe metadata, or walkthroughs are requested by the agent.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import re
from collections import defaultdict
from pathlib import Path

DIRECTIONS = {'north': (0, 1), 'east': (1, 0), 'south': (0, -1), 'west': (-1, 0)}
OPPOSITE = {'north': 'south', 'south': 'north', 'east': 'west', 'west': 'east'}
CONTAINERS = ('fridge', 'freezer', 'cupboard', 'cabinet', 'chest', 'locker', 'dresser', 'toolbox', 'box', 'oven', 'bbq')
APPLIANCES = {'roast': 'oven', 'fry': 'stove', 'grill': 'bbq'}
CUTS = ('chop', 'dice', 'slice')
CARRY = (1000, 1000)  # Distinct internal inventory coordinate, not physical geometry.


def move(cell, direction):
    dx, dy = DIRECTIONS[direction]
    return cell[0] + dx, cell[1] + dy


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))


def mentions(text, phrase):
    return bool(re.search(r'(?<![a-z0-9])' + re.escape(phrase.lower()) + r'(?![a-z0-9])', text.lower()))


class Field:
    """Single-layer coordinate network: z(x,y,t,k) = sum_v b_v(x,y) w_vk(t).

    b_v are bilinear hat functions on a sparse grid; w_vk are real-valued
    optimized coefficients for semantic channels k. sigmoid(z) is the queried
    belief. Each observation optimizes only the coefficients in its support.
    Historical values are indexed directly; there is no transcript replay.
    """
    def __init__(self, exact=False):
        self.exact = exact
        self.history = defaultdict(list)
        self.version = 0
        self.updates = 0
        self.cells = set()
        self.losses = []

    def _weight(self, cell, channel, at=None):
        hist = self.history.get((cell, channel), ())
        if not hist:
            return 0.0
        if at is None:
            return hist[-1][1]
        i = bisect.bisect_right(hist, (at, float('inf'))) - 1
        return hist[i][1] if i >= 0 else 0.0

    def query(self, channel, xy, at=None):
        x,y = xy; i,j = math.floor(x), math.floor(y); a,b = x-i,y-j
        z = 0.0
        for cell, w in (((i,j),(1-a)*(1-b)), ((i+1,j),a*(1-b)),
                        ((i,j+1),(1-a)*b), ((i+1,j+1),a*b)):
            if w:
                z += w * self._weight(cell, channel, at)
        return sigmoid(z)

    def project(self, cell, channel, observed, confidence=.98):
        """Optimize masked local BCE against one observation; ignore unobserved cells."""
        target = confidence if observed else 1-confidence
        w = self._weight(cell, channel)
        before = -(target*math.log(max(sigmoid(w),1e-12)) + (1-target)*math.log(max(1-sigmoid(w),1e-12)))
        if self.exact:
            w = math.log(target/(1-target))  # direct assignment baseline
        else:
            for _ in range(24):
                w -= 2.0 * (sigmoid(w)-target)  # analytical d BCE / d logit
        self.version += 1
        self.updates += 1
        self.history[(cell, channel)].append((self.version,w))
        p = sigmoid(w)
        after = -(target*math.log(max(p,1e-12)) + (1-target)*math.log(max(1-p,1e-12)))
        self.losses.append((before, after))
        if cell != CARRY:
            self.cells.add(cell)
        return p

    def positives(self, channel, level=.80):
        return {xy for xy in self.cells if self.query(channel,xy) > level}

    def neighbors(self, cell):
        return [(direction,move(cell,direction)) for direction in DIRECTIONS
                if self.query('exit:'+direction,cell)>.75]

    def relax(self, terminals, start, max_horizon=64, cost=.035):
        """Backward goal-field relaxation on local spatial channels.

        V_{n+1}(x)=max(goal(x), max_d[V_n(x+d)-cost]).  Unobserved
        boundary cells can be exploration goals. Actual coefficients are never
        modified by this imagined future computation.
        """
        cells = set(self.cells) | set(terminals) | {start}
        cells |= {to for cell in tuple(cells) for _,to in self.neighbors(cell)}
        values = {xy: terminals.get(xy,-1e6) for xy in cells}
        for _ in range(max_horizon):
            nxt = {xy: max(terminals.get(xy,-1e6),
                           max((values.get(to,-1e6)-cost for _,to in self.neighbors(xy)),default=-1e6))
                   for xy in cells}
            if all(abs(nxt[xy]-values[xy])<1e-10 for xy in cells):
                values=nxt; break
            values=nxt
        path=[]; cursor=start
        for _ in range(max_horizon):
            if terminals.get(cursor,-1e6) >= values.get(cursor,-1e6)-1e-8:
                return path, cursor, values.get(start,-1e6)
            options = self.neighbors(cursor)
            if not options:
                break
            d,to=max(options,key=lambda pair:values.get(pair[1],-1e6))
            if values.get(to,-1e6) <= values.get(cursor,-1e6)+1e-9:
                break
            path.append(d); cursor=to
        raise RuntimeError('No feasible field trajectory to goal')

    def render(self):
        """Fit coefficients, not a reconstruction of a saved text transcript."""
        out = []
        for cell in sorted(self.cells):
            channels = {k: round(self.query(k,cell),3) for c,k in self.history if c==cell}
            out.append({'xy': list(cell), 'beliefs':channels})
        return out


class Agent:
    def __init__(self, env, budget=100, verbose=False, memory=True, exact=False):
        self.env=env; self.budget=budget; self.verbose=verbose; self.memory=memory
        self.field=Field(exact=exact); self.pos=(0,0); self.room=''; self.trace=[]; self.plans=[]
        self.latest_projection={}; self.tracked=set(); self.closed_doors={}; self.container_attempts=set()
        self.score=0; self.done=False; self.max_score=None; self.won=False; self.taken=set()
        self.state=env.reset(); self.max_score=self.state.max_score  # evaluation ONLY
        self.assimilate(self.state)

    def log(self, *args):
        if self.verbose: print(*args, flush=True)

    def parse_room(self, text):
        m=re.search(r'-=\s*(.*?)\s*=-',text)
        return m.group(1).lower() if m else self.room

    def register(self, entity):
        """Bind a semantic channel from a newly read goal, using cell-local projections.

        Only the last visible text per cell is retained, no full dialogue replay.
        """
        entity=entity.lower()
        if entity in self.tracked: return
        self.tracked.add(entity)
        for xy,text in self.latest_projection.items():
            if mentions(text,entity): self.field.project(xy,'entity:'+entity,True)
        if mentions(self.state.inventory,entity): self.field.project(CARRY,'entity:'+entity,True)

    def assimilate(self, state):
        desc=state.description.lower(); inv=state.inventory.lower()
        room=self.parse_room(desc)
        self.room=room
        self.field.project(self.pos,'seen',True)
        if room: self.field.project(self.pos,'room:'+room,True)
        self.latest_projection[self.pos]=desc
        # All generated cooking rooms use explicit cardinal direction expressions.
        # Only the current room is visible; absence of an entity is not evidence
        # of its nonexistence (closed containers / unvisited cells).
        for d in DIRECTIONS:
            exposed=mentions(desc,d)
            self.field.project(self.pos,'exit:'+d,exposed)
            if exposed:
                self.field.cells.add(move(self.pos,d))
            pat=r'\b(closed|open)\s+([a-z][a-z -]*?door)\s+leading\s+'+d+r'\b'
            m=re.search(pat,desc)
            if m:
                self.closed_doors[self.pos,d]=(m.group(1)=='closed',m.group(2).strip())
                self.field.project(self.pos,'closed:'+d,m.group(1)=='closed')
        for entity in self.tracked:
            held=mentions(inv,entity)
            self.field.project(CARRY,'entity:'+entity,held)
            if mentions(desc,entity): self.field.project(self.pos,'entity:'+entity,True)
            elif self.field.query('entity:'+entity,self.pos)>.8:
                # A formerly visible object vanished from the present projection.
                self.field.project(self.pos,'entity:'+entity,False)
            if held: self.field.project(self.pos,'entity:'+entity,False)

    def step(self, action):
        if self.done: return ''
        if len(self.trace)>=self.budget: raise RuntimeError('budget exhausted')
        previous=self.room; old=self.pos
        state,score,done=self.env.step(action)
        response=state.feedback; self.score=score; self.done=done
        self.won=bool(re.search(r'\b(you won|you win|you have won|the end)\b',response,re.I)) if done else False
        self.state=state
        if action in DIRECTIONS:
            new_room=self.parse_room(state.description)
            if new_room!=previous:
                self.pos=move(old,action)
                self.field.project(old,'exit:'+action,True)
                self.field.project(self.pos,'exit:'+OPPOSITE[action],True)
            elif 'closed' not in response.lower():
                self.field.project(old,'exit:'+action,False)
        self.trace.append({'step':len(self.trace)+1,'action':action,'score':score,'room':self.parse_room(state.description)})
        self.log(f'{len(self.trace):3d} {action:<35} {score:3} {self.parse_room(state.description):<14}', ' '.join(response.split())[:130])
        if not done: self.assimilate(state)
        return response

    def check_open(self):
        # A lexical adapter for containers; deliberately not part of the neural kernel.
        text=self.latest_projection.get(self.pos,'')
        for name in CONTAINERS:
            if (self.pos,name) in self.container_attempts or not mentions(text,name): continue
            # Text often omits the word 'closed' while hiding all contents.
            # Probe a visible container once when seeking an unobserved object.
            self.container_attempts.add((self.pos,name))
            self.step('open '+name)
            if self.done: return

    def navigate_one(self, d):
        closed,name=self.closed_doors.get((self.pos,d),(False,''))
        if closed and self.field.query('closed:'+d,self.pos)>.75:
            self.step('open '+name)
        if self.done: return
        previous=self.room
        response=self.step(d)
        if self.room==previous and 'closed' in response.lower():
            # Some grammar variants encode the door name only in failure feedback.
            m=re.search(r'\b(?:the|a)\s+([a-z -]*?door)\s+is\s+closed',response.lower())
            if m:
                self.step('open '+m.group(1).strip()); self.step(d)

    def seek(self, channel, entity=None):
        if entity: self.register(entity)
        while not self.done:
            if self.field.query(channel,self.pos)>.8:
                return
            if entity:
                self.check_open()
                if self.field.query(channel,self.pos)>.8: return
            seen=self.field.positives('seen')
            candidates=self.field.positives(channel)
            if not self.memory:
                candidates &= {self.pos}  # ablation: no remembered target locations
            # Known target dominates unknown frontier; both are goal potentials.
            targets={xy:1.0 for xy in candidates}
            for xy in seen:
                for _,to in self.field.neighbors(xy):
                    if to not in seen: targets.setdefault(to,.48)
            if not targets: raise RuntimeError('no target or unexplored frontier for '+channel)
            path, end, value=self.field.relax(targets,self.pos)
            self.plans.append({'at_step':len(self.trace),'goal_channel':channel,'start':list(self.pos),
                               'end':list(end),'path':path,'value':value})
            if not path: raise RuntimeError('empty field path for '+channel)
            # Replan each action after assimilating the next observation.
            self.navigate_one(path[0])
            if entity and not self.done: self.check_open()

    def take(self, item):
        self.register(item)
        if self.field.query('entity:'+item,CARRY)>.8: return
        for _ in range(3):
            self.seek('entity:'+item,item)
            if self.done: return
            response=self.step('take '+item)
            if mentions(self.state.inventory,item):
                self.taken.add(item); return
            if 'carrying too many' in response.lower(): raise RuntimeError('inventory capacity exceeded')
            self.field.project(self.pos,'entity:'+item,False)
        raise RuntimeError('could not take '+item)

    def run(self):
        error=None
        try:
            self.seek('room:kitchen')
            recipe_text=self.step('examine cookbook')
            match=re.search(r'Ingredients:\s*(.*?)\s*Directions:\s*(.*?)(?:\n\s*>|\Z)',recipe_text,re.S|re.I)
            if not match: raise RuntimeError('recipe not recognized')
            ingredients=[s.strip().lower() for s in match[1].splitlines() if s.strip()]
            instructions=[s.strip().lower() for s in match[2].splitlines() if s.strip()]
            instructions=[s for s in instructions if re.match(r'^(chop|dice|slice|fry|roast|grill|prepare)\b',s)]
            for item in ingredients: self.take(item)
            handled_cuts=False
            if any(s.split()[0] in CUTS for s in instructions):
                try:
                    self.take('knife')
                except RuntimeError as exc:
                    if str(exc) != 'inventory capacity exceeded': raise
                    # Workbench strategy for limited inventory: temporarily stage
                    # ingredients at the knife location, perform cuts, then free
                    # the knife slot. Decisions still use observed field beliefs.
                    stage=self.pos
                    self.step('drop '+ingredients[0]); self.take('knife')
                    for cut in (s for s in instructions if s.split()[0] in CUTS):
                        verb=cut.split()[0]
                        item=re.sub(r'^'+verb+r'\s+(?:the\s+)?','',cut)
                        if not mentions(self.state.inventory,item):
                            spare=next((x for x in ingredients if x!=item and mentions(self.state.inventory,x)),None)
                            if spare is None: raise RuntimeError('no ingredient to stage')
                            self.step('drop '+spare); self.take(item)
                        self.step(f'{verb} {item} with knife')
                        if self.done: break
                    if not self.done:
                        self.step('drop knife')
                        for item in ingredients: self.take(item)
                    handled_cuts=True
                    assert self.pos == stage or self.done
            for instruction in instructions:
                if self.done: break
                verb=instruction.split()[0]
                if verb in CUTS:
                    if handled_cuts: continue
                    item=re.sub(r'^'+verb+r'\s+(?:the\s+)?','',instruction)
                    self.step(f'{verb} {item} with knife')
                elif verb in APPLIANCES:
                    item=re.sub(r'^'+verb+r'\s+(?:the\s+)?','',instruction)
                    appliance=APPLIANCES[verb]
                    self.seek('entity:'+appliance,appliance)
                    self.step(f'cook {item} with {appliance}')
                elif verb=='prepare':
                    self.seek('room:kitchen')
                    self.step('prepare meal')
            if not self.done: self.step('eat meal')
        except RuntimeError as exc:
            error=str(exc); self.log('STOP',error)
        # All score/max-score fields are used ONLY here for reporting.
        return {'game':None,'score':self.score,'max_score':self.max_score,'won':self.won,
                'steps':len(self.trace),'error':error,'field_coefficients':len(self.field.history),
                'field_updates':self.field.updates,'visited_rooms':len(self.field.positives('seen')),
                'mean_projection_loss_before':sum(x[0] for x in self.field.losses)/max(1,len(self.field.losses)),
                'mean_projection_loss_after':sum(x[1] for x in self.field.losses)/max(1,len(self.field.losses)),
                'trace':self.trace,'plans':self.plans,'field':self.field.render()}


def kernel_test():
    f=Field(); t=f.version
    assert f.query('cup',(0,0))==.5
    f.project((0,0),'cup',True); stamp=f.version
    assert f.query('cup',(0,0))>.9 and f.query('cup',(2,1))==.5
    f.project((0,0),'cup',False)
    assert f.query('cup',(0,0))<.1 and f.query('cup',(0,0),stamp)>.9 and f.query('cup',(0,0),t)==.5
    f.project((0,0),'exit:east',True); f.project((1,0),'exit:north',True)
    stamp=f.version
    path,end,_=f.relax({(1,1):1.0},(0,0))
    assert path==['east','north'] and end==(1,1) and f.version==stamp
    assert all(after<=before+1e-10 for before,after in f.losses)
    print('PASS: observation fitting, unseen uncertainty, temporal readout, goal-field relaxation, hypothetical branch isolation')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('games',nargs='*'); p.add_argument('--budget',type=int,default=100)
    p.add_argument('--verbose',action='store_true'); p.add_argument('--self-test',action='store_true')
    p.add_argument('--no-memory',action='store_true',help='Ablation: suppress spatial target recall, not a learned baseline.')
    p.add_argument('--exact',action='store_true',help='Baseline: replace gradient fitting by direct discrete observation assignment.')
    p.add_argument('--output'); args=p.parse_args()
    if args.self_test: kernel_test()
    if not args.games: return
    import textworld
    results=[]
    for path in args.games:
        env=textworld.start(path,request_infos=textworld.EnvInfos(description=True,inventory=True,max_score=True))
        try:
            agent=Agent(env,args.budget,args.verbose,not args.no_memory,args.exact)
            result=agent.run(); result['game']=str(path); results.append(result)
            print(f'{Path(path).name}: {result["score"]}/{result["max_score"]} in {result["steps"]} steps, win={result["won"]}, rooms={result["visited_rooms"]}, error={result["error"]}',flush=True)
        finally: env.close()
    if args.output: Path(args.output).write_text(json.dumps({'version':'PRA-Field 0.1','memory':not args.no_memory,'optimizer':'direct assignment' if args.exact else 'gradient fitting','results':results},indent=2))

if __name__=='__main__': main()
