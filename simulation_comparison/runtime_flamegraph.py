"""Wall-time call-stack collection and dependency-free interactive flamegraphs."""

from collections import defaultdict
import json
from pathlib import Path
import sys
import time


class WallTimeStacks:
    """Attribute elapsed time to Python/C-call stacks, excluding callback work.

    Native kernels are attributed to their Python or C-call boundary; this
    does not unwind native machine-code stacks. Timing comparisons must use
    separate unprofiled fits because collecting events changes execution.
    """

    def __init__(self, label):
        self.label = label
        self.stack = [label]
        self.keys = [None]
        self.self_ns = defaultdict(int)
        self.calls = defaultdict(int)

    def _event(self, frame, event, arg):
        if frame.f_code.co_filename == __file__:
            return
        now = time.perf_counter_ns()
        self.self_ns[tuple(self.stack)] += max(0, now - self.last_ns)
        if event == 'call':
            code = frame.f_code
            name = f'{Path(code.co_filename).name}:{code.co_name}:{code.co_firstlineno}'
            self.stack.append(name)
            self.keys.append(('python', id(frame)))
            self.calls[name] += 1
        elif event == 'c_call':
            module = getattr(arg, '__module__', None) or 'builtins'
            name = f'{module}.{getattr(arg, "__qualname__", getattr(arg, "__name__", str(arg)))} [C]'
            self.stack.append(name)
            # Bound C method objects can differ between call/return events.
            # Their owning Python frame identifies the active call reliably.
            self.keys.append(('c', id(frame)))
            self.calls[name] += 1
        elif event == 'return' and self.keys[-1] == ('python', id(frame)):
            self.stack.pop()
            self.keys.pop()
        elif event in ('c_return', 'c_exception') and self.keys[-1] == ('c', id(frame)):
            self.stack.pop()
            self.keys.pop()
        self.last_ns = time.perf_counter_ns()

    def run(self, function, *args, **kwargs):
        previous = sys.getprofile()
        started = time.perf_counter()
        self.last_ns = time.perf_counter_ns()
        sys.setprofile(self._event)
        try:
            result = function(*args, **kwargs)
        finally:
            sys.setprofile(previous)
            self.wall_seconds = time.perf_counter() - started
            self.balanced = len(self.stack) == 1
        return result

    def export(self):
        root = {'name': self.label, 'value': 0., 'children': {}}
        functions = defaultdict(float)
        for stack, duration in self.self_ns.items():
            seconds = duration / 1e9
            root['value'] += seconds
            node = root
            for name in stack[1:]:
                node = node['children'].setdefault(name, {'name': name, 'value': 0., 'children': {}})
                node['value'] += seconds
            functions[stack[-1]] += seconds

        def finalize(node):
            node['children'] = [finalize(child) for child in
                                sorted(node['children'].values(), key=lambda child: -child['value'])]
            return node

        return {'label': self.label, 'wall_seconds': self.wall_seconds,
                'attributed_seconds': root['value'], 'balanced': self.balanced,
                'tree': finalize(root),
                'functions': [{'function': name, 'self_seconds': value, 'calls': self.calls[name]}
                              for name, value in sorted(functions.items(), key=lambda item: -item[1])],
                'collapsed': [{'stack': list(stack), 'self_seconds': value / 1e9}
                              for stack, value in self.self_ns.items() if value > 0]}


def write_flamegraph_html(profiles, path):
    """Write a self-contained selector with hover details and click-to-zoom."""
    payload = json.dumps([{key: value for key, value in profile.items()
                           if key in ('label', 'wall_seconds', 'attributed_seconds', 'tree')}
                          for profile in profiles]).replace('</', '<\\/')
    template = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><title>TMLE runtime flamegraphs</title>
<style>body{font:15px system-ui;margin:28px;color:#17212b}h1{font-size:24px}
select,button{font:inherit;padding:7px;margin:5px}#chart{overflow:auto;border:1px solid #ddd}
svg text{pointer-events:none;font:11px monospace}rect{cursor:pointer;stroke:white;stroke-width:.5}
#details{font-family:monospace;min-height:3em}p{max-width:950px;line-height:1.5}</style>
<h1>TMLE runtime flamegraphs</h1>
<p>Each graph profiles one complete estimator fit. Width represents attributed wall time;
stacks grow upward. Hover for time and percentage; click a frame to zoom and Reset to return.
Use the separate unprofiled timing summaries for median runtimes. Native kernels are shown
at their Python or C-call boundary, rather than as native instruction stacks.</p>
<label>Profile <select id="profile"></select></label><button id="reset">Reset</button>
<p id="meta"></p><div id="details"></div><div id="chart"></div>
<script>const profiles=__DATA__;
const selector=document.getElementById('profile'),chart=document.getElementById('chart');
profiles.forEach((profile,index)=>{const option=document.createElement('option');
option.value=String(index);option.textContent=profile.label;selector.append(option)});
selector.value='0';
const ns='http://www.w3.org/2000/svg';
function color(s){let h=0;for(const c of s)h=((h*31)+c.charCodeAt(0))>>>0;return `hsl(${h%55},75%,72%)`}
function depth(n){return 1+Math.max(0,...n.children.map(depth))}
function draw(root){chart.replaceChildren();const p=profiles[selector.value],width=1400,row=21;
const height=Math.max(100,depth(root)*row+12);const svg=document.createElementNS(ns,'svg');
svg.setAttribute('viewBox',`0 0 ${width} ${height}`);svg.style.width='100%';svg.style.minWidth='950px';
document.getElementById('meta').textContent=`Profiled wall time: ${p.wall_seconds.toFixed(3)} s; attributed time: ${p.attributed_seconds.toFixed(3)} s. Viewing: ${root.name}`;
function frame(n,x,d){let w=width*n.value/root.value;if(w<.4)return;let y=height-(d+1)*row;
const g=document.createElementNS(ns,'g'),r=document.createElementNS(ns,'rect');
for(const [k,v] of Object.entries({x,y,width:w,height:row-1,fill:color(n.name)}))r.setAttribute(k,v);
const description=`${n.name} | ${n.value.toFixed(6)} s | ${(100*n.value/root.value).toFixed(2)}% of view`;
const title=document.createElementNS(ns,'title');title.textContent=description;g.append(title,r);
if(w>45){const t=document.createElementNS(ns,'text');t.setAttribute('x',x+3);t.setAttribute('y',y+14);
t.textContent=n.name.slice(0,Math.max(0,Math.floor((w-6)/6.6)));g.append(t)}
g.addEventListener('mouseenter',()=>document.getElementById('details').textContent=description);
g.addEventListener('click',()=>draw(n));svg.append(g);let offset=x;
for(const child of n.children){frame(child,offset,d+1);offset+=width*child.value/root.value}}
frame(root,0,0);chart.append(svg)}
function reset(){draw(profiles[selector.value].tree)}selector.onchange=reset;
document.getElementById('reset').onclick=reset;reset();</script></html>'''
    Path(path).write_text(template.replace('__DATA__', payload), encoding='utf-8')
